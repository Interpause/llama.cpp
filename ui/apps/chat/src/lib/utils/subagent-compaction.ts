import { throwIfAborted } from './abort';
import {
	compactionThreshold,
	estimateTokens,
	keptSteps,
	overflowKeptSteps,
	shouldAutoCompact,
	timingsTokens,
	toolActivityOf
} from './compaction';
import {
	type ContentPart,
	formatToolActivity,
	type Harness,
	type HarnessEvent,
	isAbortError,
	isContextOverflowError,
	type LlmTimings,
	type Message,
	type RunOptions,
	type Tool,
	type ToolActivity
} from '@ggml-org/llama-harness';
import { COMPACTION, NEWLINE } from '#lib/constants/index.ts';
import { HarnessEventType, MessageRole, MessageType } from '#lib/enums/index.ts';
import type { DatabaseMessage } from '#lib/types/index.ts';

export interface SubagentCompactionCollector {
	startCompaction(tokensBefore?: number): void;
	updateCompaction(content: string): void;
	finishCompaction(summary: string): void;
	failCompaction(error: string): void;
	cancelCompaction(): void;
}

export interface SubagentCompactionSettings {
	autoCompact: boolean;
	budgetPercent: number;
	compactionPrompt: string;
	contextTotal: number | null;
	maxTokens: number;
	preservedSteps: number;
}

export interface SubagentSummarizeParams {
	messages: Message[];
	prompt: string;
	signal?: AbortSignal;
	onChunk: (chunk: string) => void;
}

export interface SubagentCompactionDeps {
	collector: SubagentCompactionCollector;
	cwd?: string;
	home?: string | null;
	maxOverflowRetries?: number;
	publish: () => void;
	settings: () => SubagentCompactionSettings;
	summarize: (params: SubagentSummarizeParams) => Promise<{ summary: string; truncated: boolean }>;
}

const DEFAULT_MAX_OVERFLOW_RETRIES = 1;

function messageText(content: string | ContentPart[] | undefined): string {
	if (!content) return '';

	if (typeof content === 'string') return content;

	return content
		.map((part) => (part.type === 'text' ? part.text : ''))
		.filter(Boolean)
		.join(NEWLINE);
}

/**
 * Converts harness messages into lightweight DatabaseMessage rows so the
 * subagent reuses token estimation, step-retention, and tool-activity helpers.
 */
export function toDatabaseMessages(
	messages: Message[],
	priorActivity?: ToolActivity
): DatabaseMessage[] {
	const rows = messages.map((message, index): DatabaseMessage => {
		const base: DatabaseMessage = {
			children: [],
			content: messageText(message.content),
			convId: '',
			id: `subagent_${index}`,
			parent: index > 0 ? `subagent_${index - 1}` : null,
			role:
				message.role === 'assistant'
					? MessageRole.ASSISTANT
					: message.role === 'tool'
						? MessageRole.TOOL
						: message.role === 'system'
							? MessageRole.SYSTEM
							: MessageRole.USER,
			timestamp: 0,
			toolCalls: '',
			type: message.role === 'system' ? MessageType.SYSTEM : MessageType.TEXT
		};

		if (message.role === 'assistant') {
			base.reasoningContent = message.reasoning_content;
			base.toolCalls = message.tool_calls?.length ? JSON.stringify(message.tool_calls) : '';
		} else if (message.role === 'tool') {
			base.toolCallId = message.tool_call_id;
		}

		return base;
	});

	if (priorActivity) {
		rows.unshift({
			children: [],
			content: '',
			convId: '',
			id: 'subagent_prior_activity',
			parent: null,
			role: MessageRole.USER,
			timestamp: 0,
			toolActivity: priorActivity,
			toolCalls: '',
			type: MessageType.COMPACTION
		});
	}

	return rows;
}

function subagentStepStarts(messages: Message[]): number[] {
	const starts: number[] = [];

	messages.forEach((message, index) => {
		if (message.role === 'system' || message.role === 'tool') return;

		starts.push(index);
	});

	return starts;
}

/**
 * Clamps preserved steps to at most `steps - 1` so a subagent can always
 * compact whenever at least one step exists, never refusing on a high cap.
 */
export function subagentCompactionCut(
	messages: Message[],
	preserve: number
): { cut: number; kept: number } | null {
	const starts = subagentStepStarts(messages);

	if (starts.length === 0) return null;

	const kept = Math.min(Math.max(0, preserve), starts.length - 1);
	const folded = starts.length - kept;

	return {
		cut: kept > 0 ? starts[folded] : messages.length,
		kept
	};
}

function frameSummary(summary: string, activity: ToolActivity): string {
	const body = [summary, formatToolActivity(activity)].filter(Boolean).join(NEWLINE.repeat(2));

	// replacement callback keeps `$&` / `$$` inside model text literal
	return COMPACTION.CONTEXT_TEMPLATE.replace(COMPACTION.SUMMARY_PLACEHOLDER, () => body);
}

/**
 * Summarizes the older prefix of a subagent's in-memory history and returns
 * the compacted message list. Streams progress and errors into the trace collector.
 */
export async function compactSubagentMessages(
	messages: Message[],
	deps: SubagentCompactionDeps,
	options: {
		overflow: boolean;
		priorActivity?: ToolActivity;
		signal?: AbortSignal;
		tokensBefore?: number;
	}
): Promise<{ activity: ToolActivity; messages: Message[] } | null> {
	const config = deps.settings();
	const dbView = toDatabaseMessages(messages);
	const tailBudget =
		config.contextTotal === null
			? null
			: Math.floor((config.contextTotal * COMPACTION.RETAINED_CONTEXT_PERCENT) / 100);
	const baseKept = keptSteps(dbView, config.preservedSteps, tailBudget);
	const targetKept = options.overflow ? overflowKeptSteps(dbView, baseKept) : baseKept;
	const split = subagentCompactionCut(messages, targetKept);

	if (split === null) return null;

	const prefixMessages = messages.slice(0, split.cut);
	const systemPrefix = prefixMessages.filter((message) => message.role === 'system');
	const tailMessages = messages.slice(split.cut);
	const activity = toolActivityOf(toDatabaseMessages(prefixMessages, options.priorActivity), {
		cwd: deps.cwd,
		home: deps.home
	});

	let streamed = '';

	deps.collector.startCompaction(options.tokensBefore);
	deps.publish();

	try {
		const { summary, truncated } = await deps.summarize({
			messages: prefixMessages,
			onChunk: (chunk) => {
				streamed += chunk;
				deps.collector.updateCompaction(streamed);
				deps.publish();
			},
			prompt: config.compactionPrompt,
			signal: options.signal
		});

		if (truncated) throw new Error('The output limit cut the compaction summary');

		if (!summary.trim()) {
			deps.collector.cancelCompaction();
			deps.publish();

			return null;
		}

		deps.collector.finishCompaction(summary);
		deps.publish();

		const compacted: Message[] = [
			...systemPrefix,
			{ content: frameSummary(summary, activity), role: 'user' },
			...tailMessages
		];

		return { activity, messages: compacted };
	} catch (error) {
		if (isAbortError(error) || options.signal?.aborted) {
			deps.collector.cancelCompaction();
			deps.publish();

			throw error;
		}

		const message = error instanceof Error ? error.message : String(error);

		deps.collector.failCompaction(message);
		deps.publish();

		return null;
	}
}

/**
 * Runs a subagent harness loop with proactive pre-turn compaction and guarded
 * overflow recovery (covering both prompt overflow and context-end cutoffs).
 */
export async function runSubagentLoopWithCompaction(params: {
	harness: Harness;
	initialMessages: Message[];
	tools: Tool[];
	signal?: AbortSignal;
	maxTurns: number;
	onTurnLimit?: RunOptions['onTurnLimit'];
	interrupted?: RunOptions['interrupted'];
	onBeforeOverflowCompact?: () => void;
	deps: SubagentCompactionDeps;
	onEvent: (event: HarnessEvent) => void;
}): Promise<void> {
	const {
		deps,
		harness,
		initialMessages,
		interrupted,
		maxTurns,
		onBeforeOverflowCompact,
		onEvent,
		onTurnLimit,
		signal
	} = params;
	const maxOverflowRetries = deps.maxOverflowRetries ?? DEFAULT_MAX_OVERFLOW_RETRIES;

	let latestHistory = [...initialMessages];
	let lastTimings: LlmTimings | undefined;
	let carriedActivity: ToolActivity | undefined;
	let turnsUsed = 0;
	let consecutiveOverflowRetries = 0;

	const prepareTurn: RunOptions['prepareTurn'] = async (history, turnSignal) => {
		latestHistory = [...history];

		const config = deps.settings();

		if (!config.autoCompact || !lastTimings) return undefined;

		const threshold = compactionThreshold(
			config.contextTotal,
			config.budgetPercent,
			config.maxTokens
		);
		const lastAssistant = latestHistory.findLastIndex((message) => message.role === 'assistant');
		const used =
			timingsTokens(lastTimings) +
			estimateTokens(toDatabaseMessages(latestHistory.slice(lastAssistant + 1)));

		if (!shouldAutoCompact(used, threshold)) return undefined;

		const result = await compactSubagentMessages(latestHistory, deps, {
			overflow: false,
			priorActivity: carriedActivity,
			signal: turnSignal,
			tokensBefore: used
		});

		if (!result) return undefined;

		carriedActivity = result.activity;
		latestHistory = result.messages;
		lastTimings = undefined;

		return result.messages;
	};

	while (true) {
		let shouldRetry = false;
		let lastStreamingToolCallName = '';

		const events = harness.run(latestHistory, params.tools, signal, {
			interrupted,
			maxTurns: Math.max(1, maxTurns - turnsUsed),
			onTurnLimit,
			prepareTurn
		});

		for await (const event of events) {
			if (event.type === HarnessEventType.TURN_START) {
				lastStreamingToolCallName = '';
			} else if (event.type === HarnessEventType.TOOL_CALL_DELTA) {
				const name = event.toolCalls[0]?.function?.name;

				if (name) lastStreamingToolCallName = name;
			} else if (event.type === HarnessEventType.TIMINGS && event.timings) {
				lastTimings = event.timings;
			} else if (event.type === HarnessEventType.MESSAGE && !event.final) {
				latestHistory.push({
					content: event.content || undefined,
					reasoning_content: event.reasoning || undefined,
					role: 'assistant',
					tool_calls: event.toolCalls
				});
			} else if (event.type === HarnessEventType.TOOL_RESULT) {
				latestHistory.push({
					content: event.result.parts?.length
						? [{ text: event.result.content, type: 'text' }, ...event.result.parts]
						: event.result.content,
					role: 'tool',
					tool_call_id: event.toolCall.id
				});
			} else if (event.type === HarnessEventType.TURN_END) {
				turnsUsed += 1;
				consecutiveOverflowRetries = 0;
			} else if (event.type === HarnessEventType.ERROR) {
				const config = deps.settings();

				if (
					config.autoCompact &&
					isContextOverflowError(event.error) &&
					consecutiveOverflowRetries < maxOverflowRetries
				) {
					consecutiveOverflowRetries += 1;
					onBeforeOverflowCompact?.();
					const tokensBefore = lastTimings
						? timingsTokens(lastTimings)
						: estimateTokens(toDatabaseMessages(latestHistory));
					const result = await compactSubagentMessages(latestHistory, deps, {
						overflow: true,
						priorActivity: carriedActivity,
						signal,
						tokensBefore
					});

					if (result) {
						carriedActivity = result.activity;
						latestHistory = result.messages;
						lastTimings = undefined;
						shouldRetry = true;

						break;
					}
				}

				throw event.error;
			} else if (
				event.type === HarnessEventType.DONE &&
				event.reason === COMPACTION.FINISH_CUT &&
				lastStreamingToolCallName
			) {
				onEvent(event);

				throw new Error(COMPACTION.TOOL_CALL_CUT_ERROR);
			}

			onEvent(event);
		}

		if (!shouldRetry) break;
	}

	throwIfAborted(signal);
}

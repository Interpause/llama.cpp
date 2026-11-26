import type { Message } from '@ggml-org/llama-harness';
import { COMPACTION } from '#lib/constants/index.ts';
import { AttachmentType, MessageRole, MessageType } from '#lib/enums/index.ts';
import type { DatabaseMessage, DatabaseMessageExtra } from '#lib/types/index.ts';

export type AutoCompactionThreshold =
	| { kind: 'percent'; value: number }
	| { kind: 'tokens'; value: number };

const AUTO_THRESHOLD_REGEX = /^(\d+(?:\.\d+)?|\.\d+)\s*(%|k|m)?$/;
const MEDIA_TOKEN_ESTIMATE = 1000;
const CHARS_PER_TOKEN_ESTIMATE = 4;

/** Whether a message belongs to the prefix every request keeps first. */
function isPrefix(message: DatabaseMessage): boolean {
	return message.role === MessageRole.SYSTEM || message.type === MessageType.ROOT;
}

/** Whether a message is a compaction node holding its summary. */
function isBoundary(message: DatabaseMessage): boolean {
	return message.type === MessageType.COMPACTION && message.content.trim().length > 0;
}

/**
 * Where each step of a message list starts. A step is what the model reads
 * as one unit: a user message, or an assistant message with the tool
 * results that follow it, so a cut never separates a tool call from its
 * result. The prefix and the compaction nodes are no steps.
 */
function stepStarts(messages: DatabaseMessage[]): number[] {
	const starts: number[] = [];

	messages.forEach((m, i) => {
		if (isPrefix(m) || m.type === MessageType.COMPACTION || m.role === MessageRole.TOOL) return;

		starts.push(i);
	});

	return starts;
}

/**
 * Applies the compaction boundary to a branch message list before it is
 * sent to the model: the system prefix, then the last compaction node as a
 * copy whose content frames its summary, then the steps it kept right
 * before it, then everything after it. Older compaction nodes and the steps
 * they summarized are dropped. The display row stays clean while the model
 * receives the framing.
 *
 * A list without a compaction node is returned as-is.
 */
export function sliceAtLastCompaction(messages: DatabaseMessage[]): DatabaseMessage[] {
	let boundary = -1;

	for (let i = messages.length - 1; i >= 0; i--) {
		// An empty compaction node is an interrupted compaction and carries
		// no summary, so it never acts as a boundary.
		if (isBoundary(messages[i])) {
			boundary = i;

			break;
		}
	}

	if (boundary === -1) return messages;

	const before = messages.slice(0, boundary);
	const compactionNode = messages[boundary];
	const framedNode: DatabaseMessage = {
		...compactionNode,
		// a replacement function keeps the summary literal: a string would read
		// $& or $$ in it as patterns
		content: COMPACTION.CONTEXT_TEMPLATE.replace(
			COMPACTION.SUMMARY_PLACEHOLDER,
			() => compactionNode.content
		)
	};
	const steps = before.filter((m) => !isPrefix(m) && m.type !== MessageType.COMPACTION);
	const starts = stepStarts(steps);
	const kept = Math.min(compactionNode.kept ?? 0, starts.length);
	const from = kept > 0 ? starts[starts.length - kept] : steps.length;

	return [
		...before.filter(isPrefix),
		framedNode,
		...steps.slice(from),
		...messages.slice(boundary + 1)
	];
}

/**
 * Where a compaction of the list the model reads cuts it: the summary
 * request sends what comes before the cut, the very prefix the model last
 * read, so the server reuses its cache, and the preserved steps after it
 * stay as written. Null when no step lies before the preserved ones.
 */
export function compactionCut(view: DatabaseMessage[], preserve: number): number | null {
	const starts = stepStarts(view);
	const folded = starts.length - preserve;

	if (folded < 1) return null;

	return preserve > 0 ? starts[folded] : view.length;
}

/**
 * A branch is compactable when the list the model reads holds at least one
 * step before the preserved ones: anything less has nothing worth
 * summarizing.
 */
export function canCompactMessages(messages: DatabaseMessage[], preserve: number): boolean {
	return compactionCut(sliceAtLastCompaction(messages), preserve) !== null;
}

/**
 * The context size the compaction shrank: the timings of the last stamped
 * message ahead of the node, i.e. what the branch carried when the summary
 * was requested. Null while nothing ahead of the node is stamped.
 */
export function compactionTokensBefore(
	messages: DatabaseMessage[],
	node: DatabaseMessage
): number | null {
	const nodeIndex = messages.findIndex((m) => m.id === node.id);
	const timings =
		nodeIndex > 0 ? lastContextBearingMessage(messages.slice(0, nodeIndex))?.timings : undefined;

	if (!timings) return null;

	const tokens = (timings.prompt_n ?? 0) + (timings.cache_n ?? 0) + (timings.predicted_n ?? 0);

	return tokens > 0 ? tokens : null;
}

/**
 * Returns the message carrying the current context size of the branch: the
 * latest assistant turn or compaction node holding timings. A compaction
 * node is stamped with the prompt timings of the reduced context by the
 * post-compaction pre-encode, so it supersedes earlier assistant turns.
 */
export function lastContextBearingMessage(
	messages: DatabaseMessage[]
): DatabaseMessage | undefined {
	for (let i = messages.length - 1; i >= 0; i--) {
		const m = messages[i];

		if (m.role === MessageRole.ASSISTANT && m.timings) return m;

		if (m.type === MessageType.COMPACTION && m.timings) return m;
	}

	return undefined;
}

/**
 * Parses the auto-compaction remaining-context threshold setting.
 * Blank or 0 disables; decimals in (0, 1) or `<n>%` denote remaining share;
 * integers >= 1 or `<n>k` / `<n>m` (base 1000) denote remaining tokens.
 */
export function parseAutoCompactionThreshold(raw: unknown): AutoCompactionThreshold | null {
	if (typeof raw !== 'string' && typeof raw !== 'number') return null;

	const normalized = String(raw).trim().toLowerCase();

	if (!normalized) return null;

	const match = normalized.match(AUTO_THRESHOLD_REGEX);

	if (!match) return null;

	const n = Number(match[1]);
	const unit = match[2];

	if (!Number.isFinite(n) || n <= 0) return null;

	if (unit === '%') return n < 100 ? { kind: 'percent', value: n } : null;

	if (unit === 'k') return { kind: 'tokens', value: Math.round(n * 1000) };

	if (unit === 'm') return { kind: 'tokens', value: Math.round(n * 1_000_000) };

	if (n < 1) return { kind: 'percent', value: n * 100 };

	return { kind: 'tokens', value: Math.round(n) };
}

/** Resolves the minimum remaining tokens before auto-compaction fires, or null if disabled/invalid. */
export function resolveMinRemainingTokens(
	threshold: AutoCompactionThreshold | null,
	contextTotal: number | null
): number | null {
	if (!threshold || !contextTotal || contextTotal <= 0) return null;

	const minRemaining =
		threshold.kind === 'percent'
			? Math.round((threshold.value / 100) * contextTotal)
			: threshold.value;

	if (minRemaining <= 0 || minRemaining >= contextTotal) return null;

	return minRemaining;
}

/**
 * Whether auto-compaction should trigger before the next request, including an
 * anti-loop hysteresis guard against the previous post-compaction watermark.
 */
export function shouldAutoCompact(params: {
	contextTotal: number | null;
	lastCompactUsed?: number | null;
	threshold: AutoCompactionThreshold | null;
	usedTokens: number;
}): boolean {
	const { contextTotal, lastCompactUsed, threshold, usedTokens } = params;
	const minRemaining = resolveMinRemainingTokens(threshold, contextTotal);

	if (minRemaining === null || contextTotal === null) return false;

	if (contextTotal - usedTokens > minRemaining) return false;

	if (lastCompactUsed != null) {
		const hysteresis = Math.max(
			COMPACTION.AUTO_HYSTERESIS_MIN,
			Math.round(contextTotal * COMPACTION.AUTO_HYSTERESIS_RATIO)
		);

		if (usedTokens < lastCompactUsed + hysteresis) return false;
	}

	return true;
}

export interface TokenEstimatableMessage {
	content?: unknown;
	extra?: DatabaseMessageExtra[];
	reasoning_content?: string;
	reasoningContent?: string;
	role: string;
	tool_calls?: unknown;
	toolCalls?: string;
	type?: string;
}

function estimateTextTokens(text: string): number {
	return text.length > 0 ? Math.ceil(text.length / CHARS_PER_TOKEN_ESTIMATE) : 0;
}

function estimateContentTokens(content: unknown): number {
	if (typeof content === 'string') return estimateTextTokens(content);

	if (!Array.isArray(content)) return 0;

	let tokens = 0;

	for (const part of content) {
		if (!part || typeof part !== 'object') continue;

		const typed = part as { text?: unknown; type?: unknown };

		if (typed.type === 'text' && typeof typed.text === 'string') {
			tokens += estimateTextTokens(typed.text);
		} else {
			tokens += MEDIA_TOKEN_ESTIMATE;
		}
	}

	return tokens;
}

/** Conservative token estimate for a chat or harness message including attachments. */
export function estimateMessageTokens(message: TokenEstimatableMessage): number {
	let tokens = estimateContentTokens(message.content);

	const reasoning = message.reasoningContent ?? message.reasoning_content;

	if (typeof reasoning === 'string') tokens += estimateTextTokens(reasoning);

	if (typeof message.toolCalls === 'string') {
		tokens += estimateTextTokens(message.toolCalls);
	} else if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
		tokens += estimateTextTokens(JSON.stringify(message.tool_calls));
	}

	for (const extra of message.extra ?? []) {
		if (
			extra.type === AttachmentType.TEXT ||
			extra.type === AttachmentType.CONTEXT ||
			extra.type === AttachmentType.LEGACY_CONTEXT
		) {
			tokens += estimateTextTokens(extra.content ?? '');
		} else if (extra.type === AttachmentType.PDF) {
			tokens += extra.images?.length
				? extra.images.length * MEDIA_TOKEN_ESTIMATE
				: estimateTextTokens(extra.content ?? '');
		} else {
			tokens += MEDIA_TOKEN_ESTIMATE;
		}
	}

	return tokens;
}

function messageStepStarts<T extends { role: string; type?: string }>(
	messages: readonly T[]
): number[] {
	const starts: number[] = [];

	messages.forEach((m, i) => {
		if (
			m.role === MessageRole.SYSTEM ||
			m.type === MessageType.ROOT ||
			m.type === MessageType.COMPACTION ||
			m.role === MessageRole.TOOL
		) {
			return;
		}

		starts.push(i);
	});

	return starts;
}

/**
 * Auto-compaction cut that caps preserved steps at `preserve` and shrinks `kept`
 * down to 0 if needed so an oversized tail step is folded instead of looping.
 */
export function autoCompactionCut<T extends TokenEstimatableMessage>(
	view: readonly T[],
	preserve: number,
	contextTotal: number,
	minRemaining: number,
	knownUsedTokens?: number
): { cut: number; kept: number } | null {
	const starts = messageStepStarts(view);

	if (starts.length === 0) return null;

	const weights = view.map((m) => estimateMessageTokens(m));
	const estTotal = weights.reduce((sum, w) => sum + w, 0);
	const scale = knownUsedTokens && knownUsedTokens > 0 && estTotal > 0 ? knownUsedTokens / estTotal : 1;

	let prefixTokens = 0;

	for (let i = 0; i < starts[0]; i++) {
		prefixTokens += weights[i] * scale;
	}

	const summaryBudget = Math.min(
		COMPACTION.AUTO_SUMMARY_BUDGET_MAX,
		Math.round(contextTotal * COMPACTION.AUTO_SUMMARY_BUDGET_RATIO)
	);
	const targetTailBudget = Math.max(0, contextTotal - minRemaining - summaryBudget - prefixTokens);

	let kept = Math.min(Math.max(0, preserve), starts.length - 1);

	while (kept > 0) {
		const tailStart = starts[starts.length - kept];
		let tailTokens = 0;

		for (let i = tailStart; i < view.length; i++) {
			tailTokens += weights[i] * scale;
		}

		if (tailTokens <= targetTailBudget) break;

		kept--;
	}

	const folded = starts.length - kept;

	return {
		cut: kept > 0 ? starts[folded] : view.length,
		kept
	};
}

/** Rebuilds an in-memory harness message list with a framed summary and preserved tail. */
export function sliceHarnessMessages(
	messages: readonly Message[],
	cut: number,
	kept: number,
	summary: string
): Message[] {
	const starts = messageStepStarts(messages);
	const firstStep = starts[0] ?? messages.length;
	const prefix = messages.slice(0, firstStep).filter((m) => m.role === MessageRole.SYSTEM);
	const framedSummary: Message = {
		content: COMPACTION.CONTEXT_TEMPLATE.replace(COMPACTION.SUMMARY_PLACEHOLDER, () => summary),
		role: MessageRole.USER
	};

	return [...prefix, framedSummary, ...(kept > 0 ? messages.slice(cut) : [])];
}

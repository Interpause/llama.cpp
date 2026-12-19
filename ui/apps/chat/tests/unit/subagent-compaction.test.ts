import {
	ContextOverflowError,
	createHarness,
	type HarnessEvent,
	type InferenceClient,
	type InferenceEvent,
	type Message,
	type Tool
} from '@ggml-org/llama-harness';
import { describe, expect, it, vi } from 'vitest';
import { COMPACTION } from '#lib/constants/index.ts';
import { AgenticSectionType } from '#lib/enums/index.ts';
import { createSubagentTraceCollector } from '#lib/utils/subagent.ts';
import {
	compactSubagentMessages,
	runSubagentLoopWithCompaction,
	subagentCompactionCut,
	type SubagentCompactionDeps,
	type SubagentCompactionSettings
} from '#lib/utils/subagent-compaction.ts';

function defaultSettings(overrides: Partial<SubagentCompactionSettings> = {}): SubagentCompactionSettings {
	return {
		autoCompact: true,
		budgetPercent: 80,
		compactionPrompt: 'Summarize concisely.',
		contextTotal: 1000,
		maxTokens: 100,
		preservedSteps: 4,
		...overrides
	};
}

function scriptedClient(
	steps: Array<(request: { messages: Message[]; tools?: unknown[] }) => AsyncIterable<InferenceEvent>>
): { client: InferenceClient; requests: Array<{ messages: Message[]; tools?: unknown[] }> } {
	let index = 0;
	const requests: Array<{ messages: Message[]; tools?: unknown[] }> = [];

	const client: InferenceClient = {
		stream: (request) => {
			requests.push({ messages: [...request.messages], tools: request.tools });
			const step = steps[index++];

			if (!step) throw new Error(`Unexpected inference call #${index}`);

			return step(request);
		}
	};

	return { client, requests };
}

async function* eventsOf(...events: InferenceEvent[]): AsyncIterable<InferenceEvent> {
	for (const event of events) yield event;
}

describe('subagent compaction', () => {
	it('clamps preserved steps so compaction always works when at least one step exists', () => {
		const oneStep: Message[] = [
			{ content: 'sys', role: 'system' },
			{ content: 'do task', role: 'user' }
		];

		expect(subagentCompactionCut(oneStep, 10)).toEqual({ cut: 2, kept: 0 });
		expect(subagentCompactionCut([{ content: 'sys', role: 'system' }], 2)).toBeNull();

		const threeSteps: Message[] = [
			{ content: 'sys', role: 'system' },
			{ content: 'task', role: 'user' },
			{
				role: 'assistant',
				tool_calls: [{ function: { arguments: '{}', name: 'read_file' }, id: 'c1', type: 'function' }]
			},
			{ content: 'file body', role: 'tool', tool_call_id: 'c1' },
			{ content: 'follow up', role: 'user' }
		];

		expect(subagentCompactionCut(threeSteps, 10)).toEqual({ cut: 2, kept: 2 });
		expect(subagentCompactionCut(threeSteps, 1)).toEqual({ cut: 4, kept: 1 });
	});

	it('compacts proactively before a turn when timings hit the threshold and frames tool activity', async () => {
		const collector = createSubagentTraceCollector();
		const summarize = vi.fn(async ({ onChunk }: { onChunk: (chunk: string) => void }) => {
			onChunk('Read ');
			onChunk('config.ts');

			return { summary: 'Read config.ts', truncated: false };
		});
		const deps: SubagentCompactionDeps = {
			collector,
			cwd: '/repo',
			publish: vi.fn(),
			settings: () => defaultSettings({ budgetPercent: 50, contextTotal: 1000, maxTokens: 100 }),
			summarize
		};
		const readTool: Tool = {
			definition: { function: { name: 'read_file' }, type: 'function' },
			execute: async () => ({ content: 'contents' })
		};
		const { client, requests } = scriptedClient([
			() =>
				eventsOf(
					{
						timings: { cache_n: 0, predicted_n: 100, prompt_n: 450 },
						type: 'timings'
					},
					{
						toolCalls: [
							{
								function: { arguments: '{"path":"/repo/config.ts"}', name: 'read_file' },
								id: 'call_1',
								type: 'function'
							}
						],
						type: 'tool_calls'
					},
					{ reason: 'tool_calls', type: 'finish' }
				),
			() =>
				eventsOf(
					{ delta: 'All done.', type: 'text' },
					{ reason: 'stop', type: 'finish' }
				)
		]);

		await runSubagentLoopWithCompaction({
			deps,
			harness: createHarness(client),
			initialMessages: [
				{ content: 'system', role: 'system' },
				{ content: 'inspect repo', role: 'user' }
			],
			maxTurns: 5,
			onEvent: (event: HarnessEvent) => collector.apply(event, '/repo'),
			tools: [readTool]
		});

		expect(summarize).toHaveBeenCalledTimes(1);
		expect(requests[1].messages[0].role).toBe('system');
		expect(requests[1].messages[1].role).toBe('user');
		expect(String(requests[1].messages[1].content)).toContain('Read config.ts');

		const { finalText, sections } = collector.finalize();

		expect(finalText).toBe('All done.');
		expect(sections.some((s) => s.type === AgenticSectionType.COMPACTION)).toBe(true);
		expect(
			sections.find((s) => s.type === AgenticSectionType.COMPACTION)?.compactionTokensBefore
		).toBeGreaterThanOrEqual(550);
	});

	it('recovers from thinking/output cutoff (ContextOverflowError) instead of dying silently', async () => {
		const collector = createSubagentTraceCollector();
		const summarize = vi.fn(async () => ({
			summary: 'Compacted after thinking hit context end.',
			truncated: false
		}));
		const deps: SubagentCompactionDeps = {
			collector,
			publish: vi.fn(),
			settings: () => defaultSettings({ preservedSteps: 5 }),
			summarize
		};
		const { client, requests } = scriptedClient([
			async function* () {
				yield { delta: 'long thinking...', type: 'reasoning' };
				yield {
					timings: { cache_n: 0, predicted_n: 900, prompt_n: 99 },
					type: 'timings'
				};
				yield { reason: COMPACTION.FINISH_CUT, type: 'finish' };
				throw new ContextOverflowError(COMPACTION.CONTEXT_END_ERROR);
			},
			() =>
				eventsOf(
					{ delta: 'Recovered answer.', type: 'text' },
					{ reason: 'stop', type: 'finish' }
				)
		]);

		await runSubagentLoopWithCompaction({
			deps,
			harness: createHarness(client),
			initialMessages: [
				{ content: 'system', role: 'system' },
				{ content: 'hard task', role: 'user' }
			],
			maxTurns: 4,
			onEvent: (event: HarnessEvent) => collector.apply(event),
			tools: []
		});

		expect(summarize).toHaveBeenCalledTimes(1);
		expect(requests).toHaveLength(2);
		expect(String(requests[1].messages[1].content)).toContain(
			'Compacted after thinking hit context end.'
		);
		expect(collector.finalize().finalText).toBe('Recovered answer.');
	});

	it('recovers from prompt overflow with only one step and stops after consecutive overflow limit', async () => {
		const collector = createSubagentTraceCollector();
		const summarize = vi.fn(async () => ({ summary: 'Trimmed prompt.', truncated: false }));
		const deps: SubagentCompactionDeps = {
			collector,
			maxOverflowRetries: 1,
			publish: vi.fn(),
			settings: () => defaultSettings({ preservedSteps: 4 }),
			summarize
		};
		const { client } = scriptedClient([
			async function* () {
				throw new ContextOverflowError('prompt too long', { n_ctx: 1000, n_prompt_tokens: 1200 });
			},
			async function* () {
				throw new ContextOverflowError('still too long', { n_ctx: 1000, n_prompt_tokens: 1100 });
			}
		]);

		await expect(
			runSubagentLoopWithCompaction({
				deps,
				harness: createHarness(client),
				initialMessages: [
					{ content: 'system', role: 'system' },
					{ content: 'huge prompt', role: 'user' }
				],
				maxTurns: 4,
				onEvent: (event: HarnessEvent) => collector.apply(event),
				tools: []
			})
		).rejects.toThrow('still too long');

		expect(summarize).toHaveBeenCalledTimes(1);
	});

	it('surfaces truncated compaction summary errors in the trace collector', async () => {
		const collector = createSubagentTraceCollector();
		const deps: SubagentCompactionDeps = {
			collector,
			publish: vi.fn(),
			settings: () => defaultSettings(),
			summarize: async () => ({ summary: 'cut off', truncated: true })
		};

		const result = await compactSubagentMessages(
			[
				{ content: 'system', role: 'system' },
				{ content: 'task', role: 'user' }
			],
			deps,
			{ overflow: true, tokensBefore: 950 }
		);

		expect(result).toBeNull();
		expect(collector.finalize().sections).toEqual([
			{
				compactionError: 'The output limit cut the compaction summary',
				compactionTokensBefore: 950,
				content: 'The output limit cut the compaction summary',
				type: AgenticSectionType.COMPACTION
			}
		]);
	});

	it('discards abandoned reasoning and streaming tool calls before retrying on overflow', async () => {
		const collector = createSubagentTraceCollector();
		const deps: SubagentCompactionDeps = {
			collector,
			publish: vi.fn(),
			settings: () => defaultSettings({ preservedSteps: 2 }),
			summarize: async () => ({ summary: 'Compacted after aborted tool call.', truncated: false })
		};
		const { client } = scriptedClient([
			async function* () {
				yield { delta: 'aborted reasoning', type: 'reasoning' };
				yield {
					toolCalls: [{ function: { arguments: '{"path":"a', name: 'read_file' }, id: 'phantom_1' }],
					type: 'tool_calls'
				};
				yield {
					timings: { cache_n: 0, predicted_n: 900, prompt_n: 99 },
					type: 'timings'
				};
				yield { reason: COMPACTION.FINISH_CUT, type: 'finish' };
				throw new ContextOverflowError(COMPACTION.CONTEXT_END_ERROR);
			},
			() =>
				eventsOf(
					{ delta: 'Clean retry answer.', type: 'text' },
					{ reason: 'stop', type: 'finish' }
				)
		]);

		await runSubagentLoopWithCompaction({
			deps,
			harness: createHarness(client),
			initialMessages: [
				{ content: 'system', role: 'system' },
				{ content: 'task', role: 'user' }
			],
			maxTurns: 4,
			onBeforeOverflowCompact: () => collector.discardPendingTurn(),
			onEvent: (event: HarnessEvent) => collector.apply(event),
			tools: []
		});

		const { finalText, sections } = collector.finalize();

		expect(finalText).toBe('Clean retry answer.');
		expect(
			sections.some(
				(s) =>
					s.type === AgenticSectionType.TOOL_CALL ||
					s.type === AgenticSectionType.TOOL_CALL_STREAMING ||
					s.type === AgenticSectionType.REASONING_PENDING ||
					s.type === AgenticSectionType.REASONING
			)
		).toBe(false);
		expect(sections.map((s) => s.type)).toEqual([
			AgenticSectionType.COMPACTION,
			AgenticSectionType.TEXT
		]);
	});
});

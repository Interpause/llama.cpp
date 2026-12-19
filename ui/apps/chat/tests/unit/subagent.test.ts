import type { HarnessEvent } from '@ggml-org/llama-harness';
import {
	SUBAGENT_EMPTY_RESPONSE,
	SUBAGENT_SYSTEM_PROMPT,
	SUBAGENT_TURN_LIMIT_NOTICE
} from '#lib/constants/index.ts';
import { AgenticSectionType, HarnessEventType } from '#lib/enums/index.ts';
import {
	buildSubagentMessages,
	createSubagentTraceCollector,
	formatSubagentLabel,
	parseSubagentArgs
} from '#lib/utils/index.ts';
import { describe, expect, it } from 'vitest';

describe('subagent utils', () => {
	it('parses prompt and optional description', () => {
		expect(
			parseSubagentArgs({ description: '  Inspect repo  ', prompt: '  List files  ' })
		).toEqual({
			description: 'Inspect repo',
			prompt: 'List files'
		});
		expect(parseSubagentArgs({ description: '   ', prompt: 'Go' })).toEqual({
			description: undefined,
			prompt: 'Go'
		});
		expect(() => parseSubagentArgs({})).toThrow('Missing required "prompt" parameter.');
		expect(() => parseSubagentArgs({ prompt: '   ' })).toThrow(
			'Missing required "prompt" parameter.'
		);
	});

	it('formats short subagent labels', () => {
		expect(formatSubagentLabel()).toBe('Subagent');
		expect(formatSubagentLabel('Check tests')).toBe('Subagent (Check tests)');
		expect(formatSubagentLabel('x'.repeat(80))).toBe(`Subagent (${'x'.repeat(57)}...)`);
	});

	it('builds isolated [system, user] messages with optional cwd', () => {
		expect(buildSubagentMessages('Do work')).toEqual([
			{ content: SUBAGENT_SYSTEM_PROMPT, role: 'system' },
			{ content: 'Do work', role: 'user' }
		]);

		const withCwd = buildSubagentMessages('Do work', '/home/user/proj', '/home/user');

		expect(withCwd).toHaveLength(2);
		expect(withCwd[0].role).toBe('system');
		expect(withCwd[0].content).toContain(SUBAGENT_SYSTEM_PROMPT);
		expect(withCwd[0].content).toContain('~/proj');
		expect(withCwd[1]).toEqual({ content: 'Do work', role: 'user' });
	});

	it('collects multi-turn reasoning, tool updates, tool results, and final answer', () => {
		const collector = createSubagentTraceCollector();
		const call = {
			function: { arguments: '{"command":"ls"}', name: 'exec_shell_command' },
			id: 'c1',
			type: 'function' as const
		};
		const events: HarnessEvent[] = [
			{ turn: 1, type: HarnessEventType.TURN_START },
			{ delta: 'plan', type: HarnessEventType.REASONING },
			{
				toolCalls: [
					{ function: { arguments: '{"command":"ls"}', name: 'exec_shell_command' }, id: 'c1' }
				],
				type: HarnessEventType.TOOL_CALL_DELTA
			},
			{
				content: '',
				final: false,
				reasoning: 'plan',
				toolCalls: [call],
				type: HarnessEventType.MESSAGE
			},
			{ content: 'file1\n', toolCall: call, type: HarnessEventType.TOOL_UPDATE },
			{
				result: { content: 'file1\nfile2' },
				skipped: false,
				toolCall: call,
				type: HarnessEventType.TOOL_RESULT
			},
			{ turn: 2, type: HarnessEventType.TURN_START },
			{ delta: 'Found 2 files.', type: HarnessEventType.TEXT },
			{ content: 'Found 2 files.', final: true, type: HarnessEventType.MESSAGE },
			{ reason: 'complete', type: HarnessEventType.DONE }
		];

		for (const event of events) collector.apply(event, '/repo');

		const { finalText, sections } = collector.finalize();

		expect(finalText).toBe('Found 2 files.');
		expect(sections).toEqual([
			{ content: 'plan', type: AgenticSectionType.REASONING },
			{
				content: 'file1\nfile2',
				toolArgs: '{"command":"ls"}',
				toolCallId: 'c1',
				toolCwd: '/repo',
				toolName: 'exec_shell_command',
				toolResult: 'file1\nfile2',
				toolResultExtras: undefined,
				type: AgenticSectionType.TOOL_CALL
			},
			{ content: 'Found 2 files.', type: AgenticSectionType.TEXT }
		]);
	});

	it('handles empty response and turn limit notice', () => {
		const empty = createSubagentTraceCollector();

		empty.apply({ reason: 'complete', type: HarnessEventType.DONE });
		expect(empty.finalize().finalText).toBe(SUBAGENT_EMPTY_RESPONSE);

		const limited = createSubagentTraceCollector();

		limited.apply({ turn: 1, type: HarnessEventType.TURN_START });
		limited.apply({ content: 'Partial', final: true, type: HarnessEventType.MESSAGE });
		limited.apply({ reason: 'turn_limit', type: HarnessEventType.DONE });
		expect(limited.finalize().finalText).toBe(`Partial\n\n${SUBAGENT_TURN_LIMIT_NOTICE}`);
	});

	it('tracks compaction sections, failures, and drops unfinished ones on cancel or finalize', () => {
		const collector = createSubagentTraceCollector();

		collector.startCompaction(12000);
		collector.updateCompaction('partial ');
		collector.finishCompaction('summary text');
		collector.startCompaction(10000);
		collector.failCompaction('summary truncated');
		collector.startCompaction(8000);
		collector.cancelCompaction();
		collector.startCompaction(9000);

		const { sections } = collector.finalize();

		expect(sections).toEqual([
			{
				compactionTokensBefore: 12000,
				content: 'summary text',
				type: AgenticSectionType.COMPACTION
			},
			{
				compactionError: 'summary truncated',
				compactionTokensBefore: 10000,
				content: 'summary truncated',
				type: AgenticSectionType.COMPACTION
			}
		]);
	});

	it('discards pending turn sections and restores lastText on discardPendingTurn', () => {
		const collector = createSubagentTraceCollector();

		collector.apply({ turn: 1, type: HarnessEventType.TURN_START });
		collector.apply({ content: 'Earlier answer', final: true, type: HarnessEventType.MESSAGE });
		collector.apply({ turn: 2, type: HarnessEventType.TURN_START });
		collector.apply({ delta: 'thinking...', type: HarnessEventType.REASONING });
		collector.apply({
			toolCalls: [{ function: { arguments: '{"pa', name: 'read_file' }, id: 'c_partial' }],
			type: HarnessEventType.TOOL_CALL_DELTA
		});

		collector.discardPendingTurn();

		const { finalText, sections } = collector.finalize();

		expect(finalText).toBe('Earlier answer');
		expect(sections).toEqual([{ content: 'Earlier answer', type: AgenticSectionType.TEXT }]);
	});
});

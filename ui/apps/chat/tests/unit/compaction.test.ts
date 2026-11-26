import { COMPACTION } from '#lib/constants/index.ts';
import { MessageRole, MessageType } from '#lib/enums/index.ts';
import type { DatabaseMessage } from '#lib/types/index.ts';
import {
	autoCompactionCut,
	canCompactMessages,
	compactionCut,
	compactionTokensBefore,
	parseAutoCompactionThreshold,
	resolveMinRemainingTokens,
	shouldAutoCompact,
	sliceAtLastCompaction,
	sliceHarnessMessages
} from '#lib/utils/index.ts';
import { describe, expect, it } from 'vitest';

const CONV_ID = 'conv';

function makeMessage(
	id: string,
	role: MessageRole,
	content: string,
	type: MessageType = MessageType.TEXT
): DatabaseMessage {
	return {
		children: [],
		content,
		convId: CONV_ID,
		id,
		parent: null,
		role,
		timestamp: 0,
		type
	} as DatabaseMessage;
}

function makeCompactionNode(id: string, summary: string, kept?: number): DatabaseMessage {
	return { ...makeMessage(id, MessageRole.USER, summary, MessageType.COMPACTION), kept };
}

describe('sliceAtLastCompaction', () => {
	it('returns the list unchanged when no compaction node is present', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'hi'),
			makeMessage('a1', MessageRole.ASSISTANT, 'hello')
		];

		expect(sliceAtLastCompaction(messages)).toBe(messages);
	});

	it('drops messages before the boundary and keeps the system prefix', () => {
		const system = makeMessage('s1', MessageRole.SYSTEM, 'be brief', MessageType.SYSTEM);
		const messages = [
			system,
			makeMessage('u1', MessageRole.USER, 'old question'),
			makeMessage('a1', MessageRole.ASSISTANT, 'old answer'),
			makeCompactionNode('c1', 'summary'),
			makeMessage('u2', MessageRole.USER, 'new question')
		];
		const sliced = sliceAtLastCompaction(messages);

		expect(sliced.map((m) => m.id)).toEqual(['s1', 'c1', 'u2']);
		expect(sliced[0]).toBe(system);
	});

	it('frames the compaction node content without mutating the original', () => {
		const node = makeCompactionNode('c1', 'summary text');
		const messages = [makeMessage('u1', MessageRole.USER, 'question'), node];
		const sliced = sliceAtLastCompaction(messages);
		const framed = COMPACTION.CONTEXT_TEMPLATE.replace(
			COMPACTION.SUMMARY_PLACEHOLDER,
			() => 'summary text'
		);

		expect(sliced[0].content).toBe(framed);
		expect(sliced[0].role).toBe(MessageRole.USER);
		expect(node.content).toBe('summary text');
	});

	it('frames a summary as written, whatever it holds', () => {
		const summary = "echo $HOME $& $$ $'";
		const sliced = sliceAtLastCompaction([makeCompactionNode('c1', summary)]);
		const [before, after] = COMPACTION.CONTEXT_TEMPLATE.split(COMPACTION.SUMMARY_PLACEHOLDER);

		expect(sliced[0].content).toBe(before + summary + after);
	});

	it('slices at the last boundary when the branch was compacted twice', () => {
		const messages = [
			makeCompactionNode('c1', 'first summary'),
			makeMessage('u1', MessageRole.USER, 'question'),
			makeMessage('a1', MessageRole.ASSISTANT, 'answer'),
			makeCompactionNode('c2', 'second summary'),
			makeMessage('u2', MessageRole.USER, 'follow-up')
		];
		const sliced = sliceAtLastCompaction(messages);

		expect(sliced.map((m) => m.id)).toEqual(['c2', 'u2']);
	});

	it('ignores an empty node left by an interrupted compaction', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'question'),
			makeMessage('a1', MessageRole.ASSISTANT, 'answer'),
			makeCompactionNode('c1', '')
		];

		expect(sliceAtLastCompaction(messages)).toBe(messages);
	});
});

describe('sliceAtLastCompaction with kept steps', () => {
	const ids = (messages: DatabaseMessage[]) => messages.map((m) => m.id);

	it('keeps the last steps before the node, a tool result with its call', () => {
		const messages = [
			makeMessage('s1', MessageRole.SYSTEM, 'be brief', MessageType.SYSTEM),
			makeMessage('u1', MessageRole.USER, 'first'),
			makeMessage('a1', MessageRole.ASSISTANT, 'calling'),
			makeMessage('t1', MessageRole.TOOL, 'result'),
			makeMessage('u2', MessageRole.USER, 'second'),
			makeMessage('a2', MessageRole.ASSISTANT, 'answer'),
			makeCompactionNode('c1', 'summary', 3),
			makeMessage('u3', MessageRole.USER, 'next')
		];

		expect(ids(sliceAtLastCompaction(messages))).toEqual([
			's1',
			'c1',
			'a1',
			't1',
			'u2',
			'a2',
			'u3'
		]);
	});

	it('counts the kept steps across an older node, which it drops', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'first'),
			makeMessage('a1', MessageRole.ASSISTANT, 'one'),
			makeCompactionNode('c1', 'first summary', 1),
			makeMessage('u2', MessageRole.USER, 'second'),
			makeMessage('a2', MessageRole.ASSISTANT, 'two'),
			makeCompactionNode('c2', 'second summary', 3),
			makeMessage('u3', MessageRole.USER, 'next')
		];

		expect(ids(sliceAtLastCompaction(messages))).toEqual(['c2', 'a1', 'u2', 'a2', 'u3']);
	});

	it('keeps every step when it keeps more than there are, and none without kept', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'first'),
			makeMessage('a1', MessageRole.ASSISTANT, 'one'),
			makeCompactionNode('c1', 'summary', 9)
		];

		expect(ids(sliceAtLastCompaction(messages))).toEqual(['c1', 'u1', 'a1']);
		expect(
			ids(sliceAtLastCompaction([...messages.slice(0, 2), makeCompactionNode('c1', 's')]))
		).toEqual(['c1']);
	});
});

describe('compactionCut', () => {
	const view = [
		makeMessage('s1', MessageRole.SYSTEM, 'be brief', MessageType.SYSTEM),
		makeMessage('u1', MessageRole.USER, 'first'),
		makeMessage('a1', MessageRole.ASSISTANT, 'calling'),
		makeMessage('t1', MessageRole.TOOL, 'result'),
		makeMessage('u2', MessageRole.USER, 'second'),
		makeMessage('a2', MessageRole.ASSISTANT, 'answer')
	];

	it('cuts before the preserved steps, never between a call and its result', () => {
		expect(compactionCut(view, 2)).toBe(4);
		expect(compactionCut(view, 3)).toBe(2);
		expect(compactionCut(view, 0)).toBe(view.length);
	});

	it('cuts nowhere when no step lies before the preserved ones', () => {
		expect(compactionCut(view, 4)).toBeNull();
		expect(compactionCut(view, 5)).toBeNull();
	});

	it('leaves the preserved steps as the model reads them once compacted', () => {
		const cut = compactionCut(view, 2)!;
		const compacted = sliceAtLastCompaction([...view, makeCompactionNode('c1', 'summary', 2)]);

		expect(compacted.slice(2)).toEqual(view.slice(cut));
		expect(compacted.slice(0, 2).map((m) => m.id)).toEqual(['s1', 'c1']);
	});
});

describe('canCompactMessages', () => {
	it('rejects a branch with no step before the preserved ones', () => {
		expect(canCompactMessages([makeMessage('u1', MessageRole.USER, 'hi')], 1)).toBe(false);
	});

	it('accepts a branch with a step before the preserved ones', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'hi'),
			makeMessage('a1', MessageRole.ASSISTANT, 'hello')
		];

		expect(canCompactMessages(messages, 1)).toBe(true);
		expect(canCompactMessages(messages, 2)).toBe(false);
	});

	it('rejects a branch with nothing new since the last compaction', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'hi'),
			makeMessage('a1', MessageRole.ASSISTANT, 'hello'),
			makeCompactionNode('c1', 'summary', 1)
		];

		expect(canCompactMessages(messages, 1)).toBe(false);
	});

	it('accepts a compacted branch once a new step exists past the preserved ones', () => {
		const messages = [
			makeCompactionNode('c1', 'summary'),
			makeMessage('u1', MessageRole.USER, 'next'),
			makeMessage('a1', MessageRole.ASSISTANT, 'reply')
		];

		expect(canCompactMessages(messages, 1)).toBe(true);
	});

	it('accepts a branch whose trailing compaction node is empty', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'hi'),
			makeMessage('a1', MessageRole.ASSISTANT, 'hello'),
			makeCompactionNode('c1', '')
		];

		expect(canCompactMessages(messages, 1)).toBe(true);
	});
});

describe('compactionTokensBefore', () => {
	function withTimings(
		message: DatabaseMessage,
		timings: { cache_n?: number; predicted_n?: number; prompt_n?: number }
	): DatabaseMessage {
		return { ...message, timings } as DatabaseMessage;
	}

	it('reports the context the branch carried before the compaction', () => {
		const previous = withTimings(makeMessage('a1', MessageRole.ASSISTANT, 'hello'), {
			cache_n: 200,
			predicted_n: 118,
			prompt_n: 42000
		});
		const node = makeCompactionNode('c1', 'summary');

		expect(compactionTokensBefore([previous, node], node)).toBe(42318);
	});

	it('ignores the node own stamped timings', () => {
		const previous = withTimings(makeMessage('a1', MessageRole.ASSISTANT, 'hello'), {
			prompt_n: 42000
		});
		const node = withTimings(makeCompactionNode('c1', 'summary'), { prompt_n: 3204 });

		expect(compactionTokensBefore([previous, node], node)).toBe(42000);
	});

	it('reports nothing while no message ahead of the node is stamped', () => {
		const previous = makeMessage('a1', MessageRole.ASSISTANT, 'hello');
		const node = withTimings(makeCompactionNode('c1', 'summary'), { prompt_n: 3204 });

		expect(compactionTokensBefore([previous, node], node)).toBeNull();
	});

	it('reports nothing when the node is the first message', () => {
		expect(
			compactionTokensBefore(
				[makeCompactionNode('c1', 'summary')],
				makeCompactionNode('c1', 'summary')
			)
		).toBeNull();
	});

	it('falls back to the previous compaction node when no turn follows it', () => {
		const earlier = withTimings(makeCompactionNode('c0', 'older'), { prompt_n: 2800 });
		const node = makeCompactionNode('c1', 'summary');

		expect(compactionTokensBefore([earlier, node], node)).toBe(2800);
	});
});

describe('parseAutoCompactionThreshold', () => {
	it('returns null for blank, zero, or invalid inputs', () => {
		expect(parseAutoCompactionThreshold('')).toBeNull();
		expect(parseAutoCompactionThreshold('   ')).toBeNull();
		expect(parseAutoCompactionThreshold('0')).toBeNull();
		expect(parseAutoCompactionThreshold(0)).toBeNull();
		expect(parseAutoCompactionThreshold('0%')).toBeNull();
		expect(parseAutoCompactionThreshold('0k')).toBeNull();
		expect(parseAutoCompactionThreshold('-5')).toBeNull();
		expect(parseAutoCompactionThreshold('100%')).toBeNull();
		expect(parseAutoCompactionThreshold('abc')).toBeNull();
		expect(parseAutoCompactionThreshold('16kb')).toBeNull();
	});

	it('parses decimals in (0, 1) and percentages as percent remaining', () => {
		expect(parseAutoCompactionThreshold('0.2')).toEqual({ kind: 'percent', value: 20 });
		expect(parseAutoCompactionThreshold('.75')).toEqual({ kind: 'percent', value: 75 });
		expect(parseAutoCompactionThreshold('20%')).toEqual({ kind: 'percent', value: 20 });
		expect(parseAutoCompactionThreshold('12.5 %')).toEqual({ kind: 'percent', value: 12.5 });
	});

	it('parses unitless >= 1 and k/m suffixes (base 1000) as tokens remaining', () => {
		expect(parseAutoCompactionThreshold('1')).toEqual({ kind: 'tokens', value: 1 });
		expect(parseAutoCompactionThreshold('8192')).toEqual({ kind: 'tokens', value: 8192 });
		expect(parseAutoCompactionThreshold('16k')).toEqual({ kind: 'tokens', value: 16000 });
		expect(parseAutoCompactionThreshold('4.5K')).toEqual({ kind: 'tokens', value: 4500 });
		expect(parseAutoCompactionThreshold('1m')).toEqual({ kind: 'tokens', value: 1_000_000 });
		expect(parseAutoCompactionThreshold('1.5 M')).toEqual({ kind: 'tokens', value: 1_500_000 });
	});
});

describe('resolveMinRemainingTokens & shouldAutoCompact', () => {
	it('ignores thresholds >= contextTotal', () => {
		expect(resolveMinRemainingTokens({ kind: 'tokens', value: 32000 }, 16000)).toBeNull();
		expect(resolveMinRemainingTokens({ kind: 'tokens', value: 16000 }, 16000)).toBeNull();
		expect(
			shouldAutoCompact({
				contextTotal: 16000,
				threshold: { kind: 'tokens', value: 32000 },
				usedTokens: 15000
			})
		).toBe(false);
	});

	it('triggers when remaining hits or falls below threshold', () => {
		const threshold = { kind: 'percent', value: 20 } as const;

		expect(shouldAutoCompact({ contextTotal: 10000, threshold, usedTokens: 7999 })).toBe(false);
		expect(shouldAutoCompact({ contextTotal: 10000, threshold, usedTokens: 8000 })).toBe(true);
		expect(shouldAutoCompact({ contextTotal: 10000, threshold, usedTokens: 9000 })).toBe(true);
	});

	it('suppresses re-triggering until usage grows by hysteresis beyond lastCompactUsed', () => {
		const threshold = { kind: 'tokens', value: 2000 } as const;

		expect(
			shouldAutoCompact({
				contextTotal: 20000,
				lastCompactUsed: 18500,
				threshold,
				usedTokens: 19000
			})
		).toBe(false);
		expect(
			shouldAutoCompact({
				contextTotal: 20000,
				lastCompactUsed: 18500,
				threshold,
				usedTokens: 19524
			})
		).toBe(true);
	});
});

describe('autoCompactionCut & sliceHarnessMessages', () => {
	it('keeps up to preserve steps when they fit within budget', () => {
		const view = [
			makeMessage('s1', MessageRole.SYSTEM, 'sys', MessageType.SYSTEM),
			makeMessage('u1', MessageRole.USER, 'first'),
			makeMessage('a1', MessageRole.ASSISTANT, 'reply1'),
			makeMessage('u2', MessageRole.USER, 'second'),
			makeMessage('a2', MessageRole.ASSISTANT, 'reply2')
		];

		expect(autoCompactionCut(view, 2, 10000, 2000)).toEqual({ cut: 3, kept: 2 });
	});

	it('shrinks kept down to 0 when an oversized step sits in the tail', () => {
		const huge = 'x'.repeat(28000);
		const view = [
			makeMessage('u1', MessageRole.USER, 'first'),
			makeMessage('a1', MessageRole.ASSISTANT, 'reply1'),
			makeMessage('u2', MessageRole.USER, 'second'),
			makeMessage('a2', MessageRole.ASSISTANT, huge)
		];

		expect(autoCompactionCut(view, 2, 8000, 1000)).toEqual({ cut: 4, kept: 0 });
	});

	it('returns null when no steps exist', () => {
		expect(autoCompactionCut([], 2, 8000, 1000)).toBeNull();
		expect(
			autoCompactionCut(
				[makeMessage('s1', MessageRole.SYSTEM, 'sys', MessageType.SYSTEM)],
				2,
				8000,
				1000
			)
		).toBeNull();
	});

	it('slices harness messages with system prefix, framed summary, and kept tail', () => {
		const messages = [
			{ content: 'sys', role: 'system' as const },
			{ content: 'old q', role: 'user' as const },
			{ content: 'old a', role: 'assistant' as const },
			{ content: 'recent q', role: 'user' as const }
		];

		const keptOne = sliceHarnessMessages(messages, 3, 1, 'summary text');

		expect(keptOne).toHaveLength(3);
		expect(keptOne[0]).toEqual({ content: 'sys', role: 'system' });
		expect(keptOne[1].role).toBe('user');
		expect(keptOne[1].content).toContain('summary text');
		expect(keptOne[2]).toEqual({ content: 'recent q', role: 'user' });

		const keptZero = sliceHarnessMessages(messages, 4, 0, 'summary text');

		expect(keptZero).toHaveLength(2);
		expect(keptZero[0]).toEqual({ content: 'sys', role: 'system' });
		expect(keptZero[1].content).toContain('summary text');
	});
});

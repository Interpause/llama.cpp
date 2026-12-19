import { formatCwdMessage } from './path-display';
import type { HarnessEvent, Message } from '@ggml-org/llama-harness';
import {
	SUBAGENT_EMPTY_RESPONSE,
	SUBAGENT_LABEL,
	SUBAGENT_LABEL_MAX_CHARS,
	SUBAGENT_SYSTEM_PROMPT,
	SUBAGENT_TURN_LIMIT_NOTICE
} from '#lib/constants/index.ts';
import { AgenticSectionType, HarnessEventType } from '#lib/enums/index.ts';
import type { AgenticSection, DatabaseMessageExtra } from '#lib/types/index.ts';

export function parseSubagentArgs(args: Record<string, unknown>): {
	description?: string;
	prompt: string;
} {
	if (typeof args.prompt !== 'string' || !args.prompt.trim()) {
		throw new Error('Missing required "prompt" parameter.');
	}

	const description = typeof args.description === 'string' ? args.description.trim() : '';

	return { description: description || undefined, prompt: args.prompt.trim() };
}

export function formatSubagentLabel(description?: string): string {
	if (!description) return SUBAGENT_LABEL;

	const short =
		description.length > SUBAGENT_LABEL_MAX_CHARS
			? `${description.slice(0, SUBAGENT_LABEL_MAX_CHARS - 3)}...`
			: description;

	return `${SUBAGENT_LABEL} (${short})`;
}

/** The subagent starts from the system prompt and the task alone; the cwd rides in the system prompt. */
export function buildSubagentMessages(
	prompt: string,
	cwd?: string,
	serverHome?: string | null
): Message[] {
	const system = cwd
		? `${SUBAGENT_SYSTEM_PROMPT}\n\n${formatCwdMessage(cwd, serverHome ?? null)}`
		: SUBAGENT_SYSTEM_PROMPT;

	return [
		{ content: system, role: 'system' },
		{ content: prompt, role: 'user' }
	];
}

/** Turns the events of a subagent run into the sections of its trace, and its final answer. */
export function createSubagentTraceCollector() {
	const sections: AgenticSection[] = [];

	let turnStart = 0;
	let lastText = '';
	let prevLastText = '';
	let hitTurnLimit = false;

	const lastOfTurn = (type: AgenticSectionType) =>
		sections.findLastIndex((section, i) => i >= turnStart && section.type === type);
	const settleReasoning = () => {
		for (let i = turnStart; i < sections.length; i++) {
			if (sections[i].type === AgenticSectionType.REASONING_PENDING) {
				sections[i].type = AgenticSectionType.REASONING;
			}
		}
	};
	const append = (type: AgenticSectionType, delta: string) => {
		const idx = lastOfTurn(type);

		if (idx < 0) sections.push({ content: delta, type });
		else sections[idx].content += delta;
	};
	const findCall = (toolCallId: string) =>
		sections.findLast((section) => section.toolCallId === toolCallId);

	return {
		apply(event: HarnessEvent, toolCwd?: string): void {
			switch (event.type) {
				case HarnessEventType.TURN_START:
					turnStart = sections.length;
					prevLastText = lastText;

					break;

				case HarnessEventType.REASONING:
					append(AgenticSectionType.REASONING_PENDING, event.delta);

					break;

				case HarnessEventType.TEXT:
					settleReasoning();
					append(AgenticSectionType.TEXT, event.delta);

					break;

				case HarnessEventType.TOOL_CALL_DELTA:
					settleReasoning();

					// the whole list of calls so far arrives each time
					for (let i = sections.length - 1; i >= turnStart; i--) {
						if (sections[i].type === AgenticSectionType.TOOL_CALL_STREAMING) {
							sections.splice(i, 1);
						}
					}

					for (const call of event.toolCalls) {
						sections.push({
							content: '',
							toolArgs: call.function?.arguments,
							toolCallId: call.id,
							toolName: call.function?.name,
							type: AgenticSectionType.TOOL_CALL_STREAMING
						});
					}

					break;

				case HarnessEventType.MESSAGE: {
					sections.length = turnStart;
					lastText = event.content;

					if (event.reasoning) {
						sections.push({ content: event.reasoning, type: AgenticSectionType.REASONING });
					}

					if (event.content.trim()) {
						sections.push({ content: event.content, type: AgenticSectionType.TEXT });
					}

					for (const call of event.toolCalls ?? []) {
						sections.push({
							content: '',
							toolArgs: call.function.arguments,
							toolCallId: call.id,
							toolName: call.function.name,
							type: event.final
								? AgenticSectionType.TOOL_CALL
								: AgenticSectionType.TOOL_CALL_PENDING
						});
					}

					break;
				}

				case HarnessEventType.TOOL_UPDATE: {
					const section = findCall(event.toolCall.id);

					if (section) {
						section.content = event.content;
						section.toolResult = event.content;
						section.toolCwd = toolCwd;
					}

					break;
				}

				case HarnessEventType.TOOL_RESULT: {
					const section = findCall(event.toolCall.id);

					if (section) {
						const details = event.result.details as
							| { attachments?: DatabaseMessageExtra[] }
							| undefined;

						section.content = event.result.content;
						section.toolResult = event.result.content;
						section.toolResultExtras = details?.attachments?.length
							? details.attachments
							: undefined;
						section.toolCwd = toolCwd;
						section.type = AgenticSectionType.TOOL_CALL;
					}

					break;
				}

				case HarnessEventType.DONE:
					if (event.reason === 'turn_limit') hitTurnLimit = true;

					break;
			}
		},

		/** Drops the current turn's sections and restores lastText when an overflow retry discards the attempt. */
		discardPendingTurn(): void {
			sections.length = turnStart;
			lastText = prevLastText;
		},

		/** Appends a pending compaction row while the subagent summarizes its history. */
		startCompaction(tokensBefore?: number): void {
			sections.push({
				compactionTokensBefore: tokensBefore,
				content: '',
				type: AgenticSectionType.COMPACTION_PENDING
			});
		},

		/** Streams summary text into the active pending compaction row. */
		updateCompaction(content: string): void {
			for (let i = sections.length - 1; i >= 0; i--) {
				if (sections[i].type === AgenticSectionType.COMPACTION_PENDING) {
					sections[i].content = content;

					break;
				}
			}
		},

		/** Finalizes the active pending compaction row with its completed summary. */
		finishCompaction(summary: string): void {
			for (let i = sections.length - 1; i >= 0; i--) {
				if (sections[i].type === AgenticSectionType.COMPACTION_PENDING) {
					sections[i].content = summary;
					sections[i].type = AgenticSectionType.COMPACTION;

					break;
				}
			}
		},

		/** Marks the active pending compaction row as failed so the error stays visible. */
		failCompaction(error: string): void {
			for (let i = sections.length - 1; i >= 0; i--) {
				if (sections[i].type === AgenticSectionType.COMPACTION_PENDING) {
					sections[i].compactionError = error;
					sections[i].content = error;
					sections[i].type = AgenticSectionType.COMPACTION;

					break;
				}
			}
		},

		/** Drops the active pending compaction row when summarization aborts or has nothing to do. */
		cancelCompaction(): void {
			for (let i = sections.length - 1; i >= 0; i--) {
				if (sections[i].type === AgenticSectionType.COMPACTION_PENDING) {
					sections.splice(i, 1);

					break;
				}
			}
		},

		/** The run is over: nothing is pending any more, and the last answer goes back to the parent. */
		finalize(): { finalText: string; sections: AgenticSection[] } {
			for (let i = sections.length - 1; i >= 0; i--) {
				const section = sections[i];

				if (section.type === AgenticSectionType.COMPACTION_PENDING) {
					sections.splice(i, 1);
				} else if (section.type === AgenticSectionType.REASONING_PENDING) {
					section.type = AgenticSectionType.REASONING;
				} else if (
					section.type === AgenticSectionType.TOOL_CALL_PENDING ||
					section.type === AgenticSectionType.TOOL_CALL_STREAMING
				) {
					section.type = AgenticSectionType.TOOL_CALL;
				}
			}

			const answer = lastText.trim();
			const finalText = hitTurnLimit
				? answer
					? `${answer}\n\n${SUBAGENT_TURN_LIMIT_NOTICE}`
					: SUBAGENT_TURN_LIMIT_NOTICE
				: answer || SUBAGENT_EMPTY_RESPONSE;

			return { finalText, sections: this.snapshot() };
		},

		/** The sections as they are now, copied so a reactive map sees a change. */
		snapshot(): AgenticSection[] {
			return sections.map((section) => ({ ...section }));
		}
	};
}

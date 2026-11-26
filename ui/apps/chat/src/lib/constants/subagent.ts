import { BuiltInTool, JsonSchemaType, ToolCallType } from '#lib/enums/index.ts';
import type { OpenAIToolDefinition } from '#lib/types/index.ts';

export const SUBAGENT_TOOL_NAME = BuiltInTool.BROWSER_RUN_SUBAGENT;

export const SUBAGENT_SYSTEM_PROMPT =
	'You are a subagent completing a delegated task. Use the available tools as needed. Your final message is returned directly to the parent assistant, so include all relevant findings, results and conclusions clearly and concisely.';

export const SUBAGENT_EMPTY_RESPONSE = 'Subagent finished without a final response.';

export const SUBAGENT_TURN_LIMIT_NOTICE = '[Subagent stopped at turn limit.]';

export const SUBAGENT_LABEL = 'Subagent';

export const SUBAGENT_LABEL_MAX_CHARS = 60;

export const SUBAGENT_SHELL_COMMAND_KEYS = ['command', 'cmd', 'shell_command'] as const;

const DESCRIPTION =
	'Run a subagent on a self-contained task. It starts with a fresh context and has the same tools as you, except this one. Only its final response comes back, so put all needed context and instructions in prompt. Several calls in one turn run in parallel.';

export function buildSubagentToolDefinition(): OpenAIToolDefinition {
	return {
		function: {
			description: DESCRIPTION,
			name: SUBAGENT_TOOL_NAME,
			parameters: {
				properties: {
					description: {
						description: 'Short label of the task, shown in the UI',
						type: JsonSchemaType.STRING
					},
					prompt: {
						description: 'Complete instructions and context for the subagent',
						type: JsonSchemaType.STRING
					}
				},
				required: ['prompt'],
				type: JsonSchemaType.OBJECT
			}
		},
		type: ToolCallType.FUNCTION
	};
}

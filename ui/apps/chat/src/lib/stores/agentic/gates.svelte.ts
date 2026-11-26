/**
 * AgenticGates - User interaction gates for the agentic loop
 *
 * Owns the state the loop waits on between turns: tool permission requests,
 * turn-limit continue prompts and queued steering messages. The loop awaits
 * requestPermission/requestContinue; the UI resolves them through
 * resolvePermission/resolveContinue. Parallel subagents can ask at the same
 * time, so requests wait in a queue per conversation and the UI shows the
 * first. Owned by agenticStore, no host coupling.
 */

import { ToolPermissionDecision } from '#lib/enums/index.ts';
// direct imports between stores, not via the barrel, to avoid circular deps
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { permissionsStore } from '#lib/stores/permissions.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type {
	DatabaseMessageExtra,
	PendingContinueRequest,
	PendingPermissionRequest,
	SteeringMessage
} from '#lib/types/index.ts';
import { SvelteMap } from 'svelte/reactivity';

interface PermissionEntry {
	permissionKey: string | null;
	request: PendingPermissionRequest;
	resolve: (decision: ToolPermissionDecision) => void;
}

interface ContinueEntry {
	request: PendingContinueRequest;
	resolve: (shouldContinue: boolean) => void;
}

export class AgenticGates {
	/** Waiting continue requests per conversation; the first one is shown */
	private continueQueues = new SvelteMap<string, ContinueEntry[]>();
	/** Dedicated reactive state: the continue request shown (turn limit reached) */
	private pendingContinueRequests = new SvelteMap<string, PendingContinueRequest | null>();

	/** Dedicated reactive state: the permission request shown (ensures immediate UI updates) */
	private pendingPermissions = new SvelteMap<string, PendingPermissionRequest | null>();
	/** Waiting permission requests per conversation; the first one is shown */
	private permissionQueues = new SvelteMap<string, PermissionEntry[]>();

	/** Reactive: queued steering messages to inject between turns */
	private steeringMessages = new SvelteMap<string, SteeringMessage>();

	/**
	 * Drop all pending gate state for a conversation, e.g. when a flow exits.
	 */
	clear(conversationId: string): void {
		for (const entry of this.permissionQueues.get(conversationId) ?? []) {
			entry.resolve(ToolPermissionDecision.DENY);
		}

		for (const entry of this.continueQueues.get(conversationId) ?? []) entry.resolve(false);

		this.permissionQueues.delete(conversationId);
		this.continueQueues.delete(conversationId);
		this.pendingPermissions.set(conversationId, null);
		this.pendingContinueRequests.set(conversationId, null);
		this.steeringMessages.delete(conversationId);
	}

	/**
	 * Clear the pending steering message without consuming it.
	 */
	clearSteeringMessage(conversationId: string): void {
		this.steeringMessages.delete(conversationId);
	}

	/**
	 * Consume and return the pending steering message for re-sending.
	 * Called by chatStore after the agentic flow exits.
	 */
	consumePendingSteeringMessage(conversationId: string): SteeringMessage | null {
		const msg = this.steeringMessages.get(conversationId);

		if (!msg) return null;

		this.steeringMessages.delete(conversationId);

		return msg;
	}

	getPendingContinueRequest(conversationId: string): PendingContinueRequest | null {
		return this.pendingContinueRequests.get(conversationId) ?? null;
	}

	getPendingPermissionRequest(conversationId: string): PendingPermissionRequest | null {
		return this.pendingPermissions.get(conversationId) ?? null;
	}

	getPendingSteeringMessageContent(conversationId: string): string | null {
		return this.steeringMessages.get(conversationId)?.content ?? null;
	}

	getPendingSteeringMessageExtras(conversationId: string): DatabaseMessageExtra[] | undefined {
		return this.steeringMessages.get(conversationId)?.extras;
	}

	hasPendingSteeringMessage(conversationId: string): boolean {
		return this.steeringMessages.has(conversationId);
	}

	/**
	 * Queue a steering message. When the current agentic turn completes,
	 * the flow exits and the caller re-sends the message as a normal chat message.
	 */
	injectSteeringMessage(
		conversationId: string,
		content: string,
		extras?: DatabaseMessageExtra[]
	): void {
		this.steeringMessages.set(conversationId, { content, extras });
	}

	async requestContinue(
		conversationId: string,
		signal?: AbortSignal,
		label?: string
	): Promise<boolean> {
		if (signal?.aborted) return false;

		return new Promise<boolean>((resolve) => {
			const entry: ContinueEntry = { request: label ? { label } : {}, resolve };
			const queue = this.continueQueues.get(conversationId) ?? [];

			queue.push(entry);
			this.continueQueues.set(conversationId, queue);
			this.syncContinue(conversationId);

			signal?.addEventListener(
				'abort',
				() => {
					const index = queue.indexOf(entry);

					if (index < 0) return;

					queue.splice(index, 1);
					this.syncContinue(conversationId);
					resolve(false);
				},
				{ once: true }
			);
		});
	}

	async requestPermission(
		conversationId: string,
		toolName: string,
		serverLabel: string,
		toolCallId: string,
		signal?: AbortSignal,
		options?: { command?: string; subagentLabel?: string }
	): Promise<ToolPermissionDecision> {
		const permissionKey = toolsStore.getPermissionKey(toolName);
		// the run's own conversation decides, not the one on screen: a run goes on in the background
		const conversation =
			conversationsStore.conversations.find((c) => c.id === conversationId) ?? null;

		if (
			permissionsStore.runsWithoutAsking(
				permissionKey,
				conversationsStore.preferences.permissionMode(conversation)
			)
		) {
			return ToolPermissionDecision.ONCE;
		}

		if (signal?.aborted) return ToolPermissionDecision.DENY;

		return new Promise<ToolPermissionDecision>((resolve) => {
			const entry: PermissionEntry = {
				permissionKey,
				request: {
					command: options?.command,
					serverLabel,
					subagentLabel: options?.subagentLabel,
					toolCallId,
					toolName
				},
				resolve
			};
			const queue = this.permissionQueues.get(conversationId) ?? [];

			queue.push(entry);
			this.permissionQueues.set(conversationId, queue);
			this.syncPermission(conversationId);

			signal?.addEventListener(
				'abort',
				() => {
					const index = queue.indexOf(entry);

					if (index < 0) return;

					queue.splice(index, 1);
					this.syncPermission(conversationId);
					resolve(ToolPermissionDecision.DENY);
				},
				{ once: true }
			);
		});
	}

	resolveContinue(conversationId: string, shouldContinue: boolean): void {
		const entry = this.continueQueues.get(conversationId)?.shift();

		if (!entry) return;

		this.syncContinue(conversationId);
		entry.resolve(shouldContinue);
	}

	resolvePermission(conversationId: string, decision: ToolPermissionDecision): void {
		const queue = this.permissionQueues.get(conversationId);
		const entry = queue?.shift();

		if (!queue || !entry) return;

		if (decision === ToolPermissionDecision.ALWAYS && entry.permissionKey) {
			permissionsStore.allowTool(entry.permissionKey);
		} else if (decision === ToolPermissionDecision.ALWAYS_SERVER) {
			const { serverLabel } = entry.request;
			const serverToolKeys = toolsStore.allTools
				.filter((t) =>
					t.serverName
						? t.serverName === serverLabel
						: toolsStore.getToolServerLabel(t.definition.function.name) === serverLabel
				)
				.map((t) => toolsStore.getPermissionKey(t.definition.function.name)!)
				.filter((k): k is string => k !== null);

			permissionsStore.allowTools(serverToolKeys);
		}

		entry.resolve(decision);

		// requests the choice now covers need no answer of their own
		for (let i = queue.length - 1; i >= 0; i--) {
			const key = queue[i].permissionKey;

			if (key && permissionsStore.hasTool(key)) {
				queue.splice(i, 1)[0].resolve(ToolPermissionDecision.ONCE);
			}
		}

		this.syncPermission(conversationId);
	}

	private syncContinue(conversationId: string): void {
		this.pendingContinueRequests.set(
			conversationId,
			this.continueQueues.get(conversationId)?.[0]?.request ?? null
		);
	}

	private syncPermission(conversationId: string): void {
		this.pendingPermissions.set(
			conversationId,
			this.permissionQueues.get(conversationId)?.[0]?.request ?? null
		);
	}
}

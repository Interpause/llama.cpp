import { describe, expect, it, vi } from 'vitest';
import { ContextOverflowError } from '@ggml-org/llama-harness';
import { MessageRole, MessageType, ToolSource } from '#lib/enums/index.ts';
import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import type { AgenticToolPolicy } from '#lib/types/agentic.js';
import type { DatabaseConversation, DatabaseMessage } from '#lib/types/index.ts';
import {
	appendAssistantNode,
	appendCompactionNode,
	type CompactionBranchIO,
	conversationCwdForCompaction,
	readBranchMessages,
	removeTipNode,
	updateNodeIfActive
} from '#lib/utils/compaction-bg.ts';

function makeMsg(
	id: string,
	convId: string,
	role: MessageRole,
	content: string,
	parent: string | null = null,
	type: MessageType = MessageType.TEXT
): DatabaseMessage {
	return {
		children: [],
		content,
		convId,
		id,
		parent,
		role,
		timestamp: 0,
		toolCalls: '',
		type
	};
}

function makeConv(id: string, currNode: string, cwd?: string): DatabaseConversation {
	return {
		currNode,
		cwd,
		id,
		lastModified: 0,
		name: id
	};
}

function createFakeIO(opts: {
	activeConvId: string | null;
	activeMessages?: DatabaseMessage[];
	conversations?: DatabaseConversation[];
	dbMessages?: DatabaseMessage[];
}) {
	let activeConvId = opts.activeConvId;
	const activeMessages = [...(opts.activeMessages ?? [])];
	const conversations = new Map((opts.conversations ?? []).map((c) => [c.id, { ...c }]));
	const dbMessages = new Map((opts.dbMessages ?? []).map((m) => [m.id, { ...m }]));
	let nextId = 1;

	const updateCurrentNodeForActive = vi.fn(async (nodeId: string) => {
		if (activeConvId && conversations.has(activeConvId)) {
			conversations.get(activeConvId)!.currNode = nodeId;
		}
	});
	const updateCurrentNodeForBackground = vi.fn(async (convId: string, nodeId: string) => {
		if (conversations.has(convId)) {
			conversations.get(convId)!.currNode = nodeId;
		}
	});
	const addMessageToActive = vi.fn((message: DatabaseMessage) => {
		activeMessages.push(message);
	});
	const removeActiveMessageAtIndex = vi.fn((index: number) => {
		activeMessages.splice(index, 1);
	});
	const updateActiveMessageAtIndex = vi.fn((index: number, updates: Partial<DatabaseMessage>) => {
		activeMessages[index] = { ...activeMessages[index], ...updates };
	});
	const deleteMessage = vi.fn(async (messageId: string) => {
		dbMessages.delete(messageId);
	});
	const createMessageBranch = vi.fn(
		async (message: Omit<DatabaseMessage, 'id'>, parentId: string | null) => {
			const created: DatabaseMessage = {
				...message,
				id: `created-${nextId++}`,
				parent: parentId
			};

			dbMessages.set(created.id, created);

			if (conversations.has(message.convId)) {
				conversations.get(message.convId)!.currNode = created.id;
			}

			return created;
		}
	);

	const io: CompactionBranchIO = {
		activeConversationId: () => activeConvId,
		activeCwd: () => (activeConvId ? conversations.get(activeConvId)?.cwd : undefined),
		activeMessages: () => activeMessages,
		addMessageToActive,
		createMessageBranch,
		deleteMessage,
		findActiveMessageIndex: (id) => activeMessages.findIndex((m) => m.id === id),
		findConversation: (id) => conversations.get(id),
		getConversation: async (id) => conversations.get(id),
		getConversationMessages: async (id) =>
			[...dbMessages.values()].filter((m) => m.convId === id),
		removeActiveMessageAtIndex,
		updateActiveMessageAtIndex,
		updateCurrentNodeForActive,
		updateCurrentNodeForBackground
	};

	return {
		activeMessages,
		addMessageToActive,
		conversations,
		createMessageBranch,
		dbMessages,
		deleteMessage,
		io,
		removeActiveMessageAtIndex,
		setActiveConv: (id: string | null) => {
			activeConvId = id;
		},
		updateActiveMessageAtIndex,
		updateCurrentNodeForActive,
		updateCurrentNodeForBackground
	};
}

describe('compaction-bg helpers', () => {
	it('reads activeMessages for the active conversation and DB branch for a background one', async () => {
		const activeMsg = makeMsg('a1', 'conv-active', MessageRole.USER, 'active prompt');
		const bgRoot = makeMsg('b0', 'conv-bg', MessageRole.SYSTEM, '', null, MessageType.ROOT);
		const bgU1 = makeMsg('b1', 'conv-bg', MessageRole.USER, 'bg first', 'b0');
		const bgAlt = makeMsg('b-alt', 'conv-bg', MessageRole.ASSISTANT, 'abandoned branch', 'b1');
		const bgA1 = makeMsg('b2', 'conv-bg', MessageRole.ASSISTANT, 'current branch', 'b1');

		const env = createFakeIO({
			activeConvId: 'conv-active',
			activeMessages: [activeMsg],
			conversations: [
				makeConv('conv-active', 'a1', '/active'),
				makeConv('conv-bg', 'b2', '/bg')
			],
			dbMessages: [activeMsg, bgRoot, bgU1, bgAlt, bgA1]
		});

		const activeBranch = await readBranchMessages(env.io, 'conv-active');

		expect(activeBranch.map((m) => m.id)).toEqual(['a1']);

		const bgBranch = await readBranchMessages(env.io, 'conv-bg');

		expect(bgBranch.map((m) => m.id)).toEqual(['b1', 'b2']);
		expect(env.activeMessages.map((m) => m.id)).toEqual(['a1']);
	});

	it('appends compaction and assistant nodes to DB without clobbering active messages', async () => {
		const activeMsg = makeMsg('a1', 'conv-active', MessageRole.USER, 'active prompt');
		const bgU1 = makeMsg('b1', 'conv-bg', MessageRole.USER, 'bg first', null);
		const env = createFakeIO({
			activeConvId: 'conv-active',
			activeMessages: [activeMsg],
			conversations: [
				makeConv('conv-active', 'a1', '/active'),
				makeConv('conv-bg', 'b1', '/bg')
			],
			dbMessages: [activeMsg, bgU1]
		});
		const addActive = vi.fn(async () =>
			makeMsg('active-compact', 'conv-active', MessageRole.USER, '', 'a1', MessageType.COMPACTION)
		);

		const bgCompact = await appendCompactionNode(env.io, 'conv-bg', 'b1', addActive);

		expect(addActive).not.toHaveBeenCalled();
		expect(bgCompact.type).toBe(MessageType.COMPACTION);
		expect(bgCompact.parent).toBe('b1');
		expect(env.conversations.get('conv-bg')?.currNode).toBe(bgCompact.id);
		expect(env.activeMessages.map((m) => m.id)).toEqual(['a1']);
		expect(env.conversations.get('conv-active')?.currNode).toBe('a1');

		const bgAssistant = await appendAssistantNode(env.io, 'conv-bg', bgCompact.id);

		expect(bgAssistant.role).toBe(MessageRole.ASSISTANT);
		expect(bgAssistant.parent).toBe(bgCompact.id);
		expect(env.addMessageToActive).not.toHaveBeenCalled();
		expect(env.activeMessages.map((m) => m.id)).toEqual(['a1']);

		const activeAssistant = await appendAssistantNode(env.io, 'conv-active', 'a1');

		expect(env.addMessageToActive).toHaveBeenCalledWith(activeAssistant);
		expect(env.activeMessages.map((m) => m.id)).toEqual(['a1', activeAssistant.id]);
	});

	it('removes a background tip node without touching the displayed conversation', async () => {
		const activeMsg = makeMsg('a1', 'conv-active', MessageRole.USER, 'active prompt');
		const bgU1 = makeMsg('b1', 'conv-bg', MessageRole.USER, 'bg first', null);
		const bgFailed = makeMsg('b2', 'conv-bg', MessageRole.ASSISTANT, 'overflowed', 'b1');
		const env = createFakeIO({
			activeConvId: 'conv-active',
			activeMessages: [activeMsg],
			conversations: [
				makeConv('conv-active', 'a1', '/active'),
				makeConv('conv-bg', 'b2', '/bg')
			],
			dbMessages: [activeMsg, bgU1, bgFailed]
		});

		await removeTipNode(env.io, 'conv-bg', bgFailed);

		expect(env.deleteMessage).toHaveBeenCalledWith('b2');
		expect(env.removeActiveMessageAtIndex).not.toHaveBeenCalled();
		expect(env.updateCurrentNodeForActive).not.toHaveBeenCalled();
		expect(env.updateCurrentNodeForBackground).toHaveBeenCalledWith('conv-bg', 'b1');
		expect(env.conversations.get('conv-bg')?.currNode).toBe('b1');
		expect(env.conversations.get('conv-active')?.currNode).toBe('a1');
		expect(env.activeMessages.map((m) => m.id)).toEqual(['a1']);
	});

	it('handles tab switch mid-removal without corrupting the newly active conversation', async () => {
		const msg1 = makeMsg('m1', 'conv-1', MessageRole.USER, 'one', null);
		const msg2 = makeMsg('m2', 'conv-1', MessageRole.ASSISTANT, 'two', 'm1');
		const other = makeMsg('o1', 'conv-2', MessageRole.USER, 'other', null);
		const env = createFakeIO({
			activeConvId: 'conv-1',
			activeMessages: [msg1, msg2],
			conversations: [makeConv('conv-1', 'm2', '/c1'), makeConv('conv-2', 'o1', '/c2')],
			dbMessages: [msg1, msg2, other]
		});

		env.deleteMessage.mockImplementationOnce(async (id) => {
			env.dbMessages.delete(id);
			env.setActiveConv('conv-2');
		});

		await removeTipNode(env.io, 'conv-1', msg2);

		expect(env.updateCurrentNodeForActive).not.toHaveBeenCalled();
		expect(env.updateCurrentNodeForBackground).toHaveBeenCalledWith('conv-1', 'm1');
		expect(env.conversations.get('conv-1')?.currNode).toBe('m1');
		expect(env.conversations.get('conv-2')?.currNode).toBe('o1');
	});

	it('guards node updates and resolves cwd for the owning conversation', () => {
		const activeMsg = makeMsg('a1', 'conv-active', MessageRole.USER, 'active');
		const env = createFakeIO({
			activeConvId: 'conv-active',
			activeMessages: [activeMsg],
			conversations: [
				makeConv('conv-active', 'a1', '/active'),
				makeConv('conv-bg', 'b1', '/bg')
			],
			dbMessages: [activeMsg]
		});

		updateNodeIfActive(env.io, 'conv-bg', 'a1', { content: 'wrong' });
		expect(env.updateActiveMessageAtIndex).not.toHaveBeenCalled();
		expect(env.activeMessages[0].content).toBe('active');

		updateNodeIfActive(env.io, 'conv-active', 'a1', { content: 'updated' });
		expect(env.activeMessages[0].content).toBe('updated');

		expect(conversationCwdForCompaction(env.io, 'conv-active')).toBe('/active');
		expect(conversationCwdForCompaction(env.io, 'conv-bg')).toBe('/bg');
	});

	it('removes from active messages if a background conversation becomes active during delete', async () => {
		const msg1 = makeMsg('m1', 'conv-bg', MessageRole.USER, 'one', null);
		const msg2 = makeMsg('m2', 'conv-bg', MessageRole.ASSISTANT, 'two', 'm1');
		const env = createFakeIO({
			activeConvId: 'conv-other',
			activeMessages: [],
			conversations: [makeConv('conv-other', 'o1'), makeConv('conv-bg', 'm2')],
			dbMessages: [msg1, msg2]
		});

		env.deleteMessage.mockImplementationOnce(async (id) => {
			env.dbMessages.delete(id);
			env.setActiveConv('conv-bg');
			env.activeMessages.push(msg1, msg2);
		});

		await removeTipNode(env.io, 'conv-bg', msg2);

		expect(env.removeActiveMessageAtIndex).toHaveBeenCalledWith(1);
		expect(env.activeMessages.map((m) => m.id)).toEqual(['m1']);
		expect(env.updateCurrentNodeForActive).toHaveBeenCalledWith('m1');
		expect(env.updateCurrentNodeForBackground).not.toHaveBeenCalled();
	});

	it('preserves toolPolicy and does not hijack processing active conversation on background overflow recovery', async () => {
		const activeConv = makeConv('conv-active', 'a1', '/active');
		const bgU1 = makeMsg('b1', 'conv-bg', MessageRole.USER, 'bg task', null);
		const bgFailed = makeMsg('b2', 'conv-bg', MessageRole.ASSISTANT, 'overflow', 'b1');
		const bgRetry = makeMsg('b3', 'conv-bg', MessageRole.ASSISTANT, '', 'b1');
		const bgPolicy: AgenticToolPolicy = {
			disabledToolCategories: [ToolSource.MCP],
			disabledTools: ['server:exec_shell_command']
		};

		vi.spyOn(conversationsStore, 'activeConversation', 'get').mockReturnValue(activeConv);
		vi.spyOn(conversationsStore, 'getConversationMessages').mockResolvedValue([bgU1, bgFailed]);
		vi.spyOn(DatabaseService, 'getConversation').mockResolvedValue(
			makeConv('conv-bg', 'b2', '/bg')
		);
		vi.spyOn(DatabaseService, 'deleteMessage').mockResolvedValue();
		vi.spyOn(DatabaseService, 'updateCurrentNode').mockResolvedValue();
		vi.spyOn(DatabaseService, 'createMessageBranch').mockResolvedValue(bgRetry);
		vi.spyOn(agentMode, 'enabled', 'get').mockReturnValue(true);

		const processingSpy = vi.spyOn(chatStore.processing, 'setActiveConversation');
		const compactSpy = vi.spyOn(chatStore, 'compactConversation').mockResolvedValue(true);
		const streamSpy = vi.spyOn(chatStore, 'streamChatCompletion').mockResolvedValue();

		vi.spyOn(chatStore, 'canCompact').mockReturnValue(true);

		const storeInternals = chatStore as unknown as {
			recoverFromOverflow: (
				convId: string,
				failedMessageId: string,
				error: ContextOverflowError,
				model?: string | null,
				toolPolicy?: AgenticToolPolicy
			) => Promise<void>;
		};

		await storeInternals.recoverFromOverflow(
			'conv-bg',
			'b2',
			new ContextOverflowError('prompt too long'),
			'bg-model',
			bgPolicy
		);

		expect(compactSpy).toHaveBeenCalledWith('conv-bg', 'bg-model', bgPolicy);
		expect(streamSpy).toHaveBeenCalledWith(
			expect.any(Array),
			bgRetry,
			undefined,
			undefined,
			'bg-model',
			undefined,
			bgPolicy
		);
		expect(processingSpy).not.toHaveBeenCalledWith('conv-bg');

		// also verify streamChatCompletion itself skips setActiveConversation for background convs
		streamSpy.mockRestore();
		vi.spyOn(chatStore.processing, 'setState').mockImplementation(() => {});
		const sendSpy = vi.spyOn(await import('#lib/services/chat.service.ts').then((m) => m.ChatService), 'sendMessage').mockResolvedValue();
		const agenticSpy = vi
			.spyOn(await import('#lib/stores/agentic/index.svelte.ts').then((m) => m.agenticStore), 'runAgenticFlow')
			.mockResolvedValue({ handled: true });

		await chatStore.streamChatCompletion(
			[bgU1],
			bgRetry,
			undefined,
			undefined,
			'bg-model',
			undefined,
			bgPolicy
		);

		expect(processingSpy).not.toHaveBeenCalledWith('conv-bg');
		expect(agenticSpy).toHaveBeenCalledWith(expect.objectContaining({ toolPolicy: bgPolicy }));
		expect(sendSpy).not.toHaveBeenCalled();

		vi.restoreAllMocks();
	});
});

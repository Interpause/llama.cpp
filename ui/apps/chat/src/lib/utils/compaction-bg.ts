import { filterByLeafNodeId } from './branching';
import { MessageRole, MessageType } from '#lib/enums/index.ts';
import type { DatabaseConversation, DatabaseMessage } from '#lib/types/index.ts';

/**
 * Storage and active-UI bridge used by compaction so a conversation running in
 * the background reads and updates its own branch in IndexedDB without touching
 * the conversation currently shown on screen.
 */
export interface CompactionBranchIO {
	activeConversationId: () => string | null;
	activeMessages: () => readonly DatabaseMessage[];
	activeCwd: () => string | undefined;
	findConversation: (convId: string) => DatabaseConversation | undefined;
	getConversation: (convId: string) => Promise<DatabaseConversation | undefined>;
	getConversationMessages: (convId: string) => Promise<DatabaseMessage[]>;
	createMessageBranch: (
		message: Omit<DatabaseMessage, 'id'>,
		parentId: string | null
	) => Promise<DatabaseMessage>;
	deleteMessage: (messageId: string) => Promise<void>;
	updateCurrentNodeForActive: (nodeId: string) => Promise<void>;
	updateCurrentNodeForBackground: (convId: string, nodeId: string) => Promise<void>;
	addMessageToActive: (message: DatabaseMessage) => void;
	findActiveMessageIndex: (messageId: string) => number;
	removeActiveMessageAtIndex: (index: number) => void;
	updateActiveMessageAtIndex: (index: number, updates: Partial<DatabaseMessage>) => void;
}

export function isActiveConversation(io: CompactionBranchIO, convId: string): boolean {
	return io.activeConversationId() === convId;
}

/**
 * Returns the active branch messages for `convId`. Reads reactive state when
 * displayed, otherwise reconstructs the branch from DB at `currNode`.
 */
export async function readBranchMessages(
	io: CompactionBranchIO,
	convId: string
): Promise<DatabaseMessage[]> {
	if (isActiveConversation(io, convId)) {
		return [...io.activeMessages()];
	}

	const allMessages = await io.getConversationMessages(convId);

	if (allMessages.length === 0) return [];

	const conv = (await io.getConversation(convId)) ?? io.findConversation(convId);
	const leafId = conv?.currNode ?? allMessages.at(-1)?.id;

	if (!leafId) return allMessages;

	const path = filterByLeafNodeId(allMessages, leafId, false);

	return path.length > 0 ? [...path] : allMessages;
}

/**
 * Creates a compaction node on `convId`'s branch. Delegates to `addActive` when
 * displayed so active root-message handling stays unchanged.
 */
export async function appendCompactionNode(
	io: CompactionBranchIO,
	convId: string,
	parentId: string | null,
	addActive: () => Promise<DatabaseMessage>
): Promise<DatabaseMessage> {
	if (isActiveConversation(io, convId)) return addActive();

	return io.createMessageBranch(
		{
			children: [],
			content: '',
			convId,
			parent: parentId,
			role: MessageRole.USER,
			timestamp: Date.now(),
			toolCalls: '',
			type: MessageType.COMPACTION
		},
		parentId
	);
}

/**
 * Creates an assistant placeholder node for `convId`, mirroring into the active
 * store only when `convId` is currently displayed.
 */
export async function appendAssistantNode(
	io: CompactionBranchIO,
	convId: string,
	parentId: string | null
): Promise<DatabaseMessage> {
	const message = await io.createMessageBranch(
		{
			children: [],
			content: '',
			convId,
			parent: parentId,
			role: MessageRole.ASSISTANT,
			timestamp: Date.now(),
			toolCalls: '',
			type: MessageType.TEXT
		},
		parentId
	);

	if (isActiveConversation(io, convId)) io.addMessageToActive(message);

	return message;
}

/**
 * Removes the tip message from `convId` and moves `currNode` back to its parent
 * without mutating the displayed conversation when `convId` is in the background.
 */
export async function removeTipNode(
	io: CompactionBranchIO,
	convId: string,
	message: DatabaseMessage
): Promise<void> {
	let removedFromActive = false;

	if (isActiveConversation(io, convId)) {
		const idx = io.findActiveMessageIndex(message.id);

		if (idx >= 0) {
			io.removeActiveMessageAtIndex(idx);
			removedFromActive = true;
		}
	}

	await io.deleteMessage(message.id);

	if (isActiveConversation(io, convId)) {
		if (!removedFromActive) {
			const idx = io.findActiveMessageIndex(message.id);

			if (idx >= 0) io.removeActiveMessageAtIndex(idx);
		}

		if (message.parent) await io.updateCurrentNodeForActive(message.parent);
	} else if (message.parent) {
		await io.updateCurrentNodeForBackground(convId, message.parent);
	}
}

export function updateNodeIfActive(
	io: CompactionBranchIO,
	convId: string,
	nodeId: string,
	updates: Partial<DatabaseMessage>
): void {
	if (!isActiveConversation(io, convId)) return;

	const idx = io.findActiveMessageIndex(nodeId);

	if (idx >= 0) io.updateActiveMessageAtIndex(idx, updates);
}

export function conversationCwdForCompaction(
	io: CompactionBranchIO,
	convId: string
): string | undefined {
	if (isActiveConversation(io, convId)) return io.activeCwd();

	return io.findConversation(convId)?.cwd;
}

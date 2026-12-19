<script lang="ts">
	import ChatMessageReasoningBlock from '../../ChatMessageReasoningBlock.svelte';
	import ChatMessageToolCallBlock from './ChatMessageToolCallBlock.svelte';
	import ChatMessageToolCallGroup from './ChatMessageToolCallGroup.svelte';
	import { parseToolArgs } from './parsers/_shared';
	import { setToolCallElapsedContext } from './tool-call-elapsed';
	import ToolCallBlock from './ToolCallBlock.svelte';
	import ToolCallTitle from './ToolCallTitle.svelte';
	import { AlertTriangle, FoldVertical, Loader2 } from '@lucide/svelte';
	import { groupToolCallRuns, isToolCallStep } from '@ggml-org/llama-harness';
	import { CollapsibleContentBlock, MarkdownContent } from '#lib/components/app/index.ts';
	import { TOOL_CALL_GROUP_MIN_CALLS } from '#lib/constants/index.ts';
	import { AgenticSectionType, BuiltInTool } from '#lib/enums/index.ts';
	import { agenticStore, settingsStore } from '#lib/stores/index.ts';
	import type { AgenticSection, DatabaseMessageExtra } from '#lib/types/index.ts';
	import { formatNumber, isSectionExpandedByDefault, toolCallShownArg } from '#lib/utils/index.ts';
	import { describeToolActivity, summarizeToolCalls } from '#lib/utils/tool-call-phrasing.ts';

	interface Props {
		section: AgenticSection;
		attachments?: DatabaseMessageExtra[];
		conversationCwd?: string;
		conversationId: string;
		open: boolean;
		isStreaming: boolean;
		isExecuting?: boolean;
		onToggle?: () => void;
	}

	let {
		attachments,
		conversationCwd,
		conversationId,
		isExecuting = false,
		isStreaming,
		onToggle,
		open,
		section
	}: Props = $props();

	// Nested calls share ids like call_0, so keep them off the parent loop timer.
	setToolCallElapsedContext(() => null);

	const showWorkInProgress = $derived(Boolean(settingsStore.config.showWorkInProgress));

	const parsedArgs = $derived(
		parseToolArgs(BuiltInTool.BROWSER_RUN_SUBAGENT, section, { partial: true })
	);
	const prompt = $derived(
		typeof parsedArgs?.prompt === 'string' && parsedArgs.prompt.trim()
			? parsedArgs.prompt.trim()
			: undefined
	);

	const liveTrace = $derived(
		isExecuting ? agenticStore.getLiveSubagentTrace(conversationId, section.toolCallId) : null
	);
	const traceSections = $derived(liveTrace?.sections ?? section.subagentTrace ?? []);
	const innerExecutingId = $derived(isExecuting ? (liveTrace?.executingToolCallId ?? null) : null);

	const liveActivity = $derived(
		isExecuting
			? describeToolActivity(traceSections, true, innerExecutingId, (name) =>
					toolCallShownArg(settingsStore.config, name)
				)
			: null
	);

	const hasInspectableTrace = $derived(
		isExecuting ||
			traceSections.some((s) => s.type !== AgenticSectionType.TEXT) ||
			traceSections.filter((s) => s.type === AgenticSectionType.TEXT).length > 1
	);

	const traceItems = $derived(
		groupToolCallRuns(
			traceSections,
			traceSections.map((_, i) => i),
			TOOL_CALL_GROUP_MIN_CALLS
		)
	);
	const lastToolIndex = $derived(traceSections.findLastIndex((s) => isToolCallStep(s)));

	let traceOpenOverride: boolean | undefined = $state(undefined);
	let expandedStates: Record<number, boolean> = $state({});
	let groupExpandedStates: Record<number, boolean> = $state({});

	const traceOpen = $derived(traceOpenOverride ?? (isExecuting && showWorkInProgress));

	function isInnerExpanded(index: number, inner: AgenticSection, inOpenGroup = false): boolean {
		if (expandedStates[index] !== undefined) return expandedStates[index];

		if (inOpenGroup && inner.toolCallId !== undefined && inner.toolCallId === innerExecutingId) {
			return true;
		}

		return isSectionExpandedByDefault(inner, {
			executingToolCallId: innerExecutingId,
			showWorkInProgress
		});
	}

	function isInnerGroupExpanded(indices: number[]): boolean {
		const state = groupExpandedStates[indices[0]];

		if (state !== undefined) return state;

		return showWorkInProgress && isExecuting && indices.includes(lastToolIndex);
	}
</script>

{#snippet renderInnerSection(inner: AgenticSection, index: number, inOpenGroup = false)}
	{#if inner.type === AgenticSectionType.TEXT}
		<div class="text-body-sm">
			<MarkdownContent content={inner.content} />
		</div>
	{:else if inner.type === AgenticSectionType.REASONING || inner.type === AgenticSectionType.REASONING_PENDING}
		<ChatMessageReasoningBlock
			isStreaming={isExecuting}
			onToggle={() => (expandedStates[index] = !isInnerExpanded(index, inner))}
			open={isInnerExpanded(index, inner)}
			section={inner}
		/>
	{:else if inner.type === AgenticSectionType.COMPACTION || inner.type === AgenticSectionType.COMPACTION_PENDING}
		{@const isPending = inner.type === AgenticSectionType.COMPACTION_PENDING}
		{@const hasError = !isPending && Boolean(inner.compactionError)}
		{@const hasBody = inner.content.trim().length > 0}
		{@const compactionTitle = isPending
			? hasBody
				? 'Compacting conversation - Generating summary'
				: 'Compacting conversation...'
			: hasError
				? 'Compaction failed'
				: inner.compactionTokensBefore
					? `Conversation compacted from ${formatNumber(inner.compactionTokensBefore)}`
					: 'Conversation compacted'}
		<CollapsibleContentBlock
			class="my-1"
			collapsible={!isPending && hasBody}
			flushBody
			icon={isPending ? Loader2 : hasError ? AlertTriangle : FoldVertical}
			iconClass={isPending ? 'size-icon-sm animate-spin' : 'size-icon-sm'}
			open={isPending || hasError}
			shimmerTitle={isPending}
			title={compactionTitle}
			variant="divider"
		>
			{#if hasError}
				<div class="text-body-sm text-destructive">{inner.compactionError}</div>
			{:else}
				<MarkdownContent class="text-muted-foreground" content={inner.content} />
			{/if}
		</CollapsibleContentBlock>
	{:else if isToolCallStep(inner)}
		<ChatMessageToolCallBlock
			attachments={inner.toolResultExtras}
			{conversationCwd}
			isExecuting={inner.toolCallId !== undefined && inner.toolCallId === innerExecutingId}
			isStreaming={isExecuting}
			onToggle={() => (expandedStates[index] = !isInnerExpanded(index, inner, inOpenGroup))}
			open={isInnerExpanded(index, inner, inOpenGroup)}
			section={inner}
		/>
	{/if}
{/snippet}

<ToolCallBlock
	emptyResultIsInterrupted
	extraLiveStreaming={isExecuting}
	{isStreaming}
	meta={null}
	{onToggle}
	{open}
	{section}
>
	{#snippet titleSnippet(phrase)}
		<span class="flex min-w-0 items-baseline gap-2">
			<ToolCallTitle
				label={phrase.label}
				target={phrase.target && phrase.quoted ? `'${phrase.target}'` : phrase.target}
			/>

			{#if isExecuting && liveActivity}
				<span class="min-w-0 truncate text-caption text-muted-foreground">{liveActivity}</span>
			{/if}
		</span>
	{/snippet}

	{#snippet children(_meta, ctx)}
		<div class="grid gap-3">
			{#if prompt}
				<div>
					<div class="mb-1 text-caption text-muted-foreground/70">Prompt</div>

					<div class="rounded bg-muted/30 px-2.5 py-2 text-body-sm whitespace-pre-wrap">
						{prompt}
					</div>
				</div>
			{/if}

			{#if hasInspectableTrace && traceSections.length > 0}
				<CollapsibleContentBlock
					onToggle={() => (traceOpenOverride = !traceOpen)}
					open={traceOpen}
					pinnedChevron
					shimmerTitle={isExecuting}
					title={liveActivity || summarizeToolCalls(traceSections) || 'Subagent steps'}
				>
					<div class="grid gap-2">
						{#each traceItems as item (Array.isArray(item) ? `g${item[0]}` : item)}
							{#if Array.isArray(item)}
								{@const groupOpen = isInnerGroupExpanded(item)}
								<ChatMessageToolCallGroup
									executingToolCallId={innerExecutingId}
									isStreaming={isExecuting}
									onToggle={() => (groupExpandedStates[item[0]] = !groupOpen)}
									open={groupOpen}
									sections={item.map((i) => traceSections[i])}
								>
									{#each item as index (index)}
										{@render renderInnerSection(traceSections[index], index, groupOpen)}
									{/each}
								</ChatMessageToolCallGroup>
							{:else}
								{@render renderInnerSection(traceSections[item], item)}
							{/if}
						{/each}
					</div>
				</CollapsibleContentBlock>
			{/if}

			{#if ctx.isInterrupted}
				<div class="rounded bg-muted/20 p-2 text-caption text-muted-foreground/70 italic">
					Subagent interrupted before it returned output
				</div>
			{:else if !isExecuting && !ctx.isPending && !ctx.isStreamingCall && section.toolResult}
				<div>
					<div class="mb-1 text-caption text-muted-foreground/70">Result</div>

					<MarkdownContent {attachments} content={section.toolResult} />
				</div>
			{/if}
		</div>
	{/snippet}
</ToolCallBlock>

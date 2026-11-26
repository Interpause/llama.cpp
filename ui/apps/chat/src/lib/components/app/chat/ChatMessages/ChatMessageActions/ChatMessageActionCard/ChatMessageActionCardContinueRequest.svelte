<script lang="ts">
	import ChatMessageActionCard from './ChatMessageActionCard.svelte';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { RotateCw } from '@lucide/svelte';

	interface Props {
		label?: string;
		onDecision: (shouldContinue: boolean) => void;
	}

	let { label, onDecision }: Props = $props();
</script>

<ChatMessageActionCard icon={RotateCw}>
	{#snippet message()}
		{#if label}
			<span class="font-semibold">{label}</span> reached the turn limit. Continue?
		{:else}
			Agentic turn limit reached. Continue?
		{/if}
	{/snippet}

	{#snippet actions()}
		<Button onclick={() => onDecision(true)} size="sm">Continue</Button>

		<Button
			class="text-destructive hover:text-destructive"
			onclick={() => onDecision(false)}
			size="sm"
			variant="destructive"
		>
			Stop
		</Button>
	{/snippet}
</ChatMessageActionCard>

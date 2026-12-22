import { RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";

interface LoadErrorProps {
	title: string;
	error: unknown;
	onRetry: () => void;
}

/** Shown in place of content whose request failed, with the way to try it again. */
export const LoadError = ({ title, error, onRetry }: LoadErrorProps) => (
	<div
		role="alert"
		className="rounded-lg border border-dashed border-border px-6 py-16 text-center"
	>
		<p className="text-sm font-medium text-foreground">{title}</p>
		<p className="mt-1 text-[13px] text-muted-foreground">
			{error instanceof Error && error.name === "ApiError"
				? error.message
				: "The server could not be reached. Check your connection, then try again."}
		</p>
		<Button variant="outline" size="sm" className="mt-5" onClick={onRetry}>
			<RotateCcw />
			Try Again
		</Button>
	</div>
);

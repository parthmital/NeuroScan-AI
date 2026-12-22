import {
	Camera,
	Contrast,
	Crosshair,
	Eraser,
	Hand,
	LayoutGrid,
	RotateCcw,
	Ruler,
	Square,
	ZoomIn,
	type LucideIcon,
} from "lucide-react";
import { Segmented } from "@/components/ui/segmented";
import {
	Tooltip,
	TooltipContent,
	TooltipTrigger,
} from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import type { Tool } from "./tools";
import { PANE_NAMES, type ViewerState } from "./use-viewer-state";

const TOOLS: { value: Tool; label: string; icon: LucideIcon }[] = [
	{ value: "crosshair", label: "Crosshair: Click to Place", icon: Crosshair },
	{ value: "pan", label: "Pan", icon: Hand },
	{ value: "zoom", label: "Zoom: Drag Up or Down", icon: ZoomIn },
	{ value: "window", label: "Contrast: Drag to Adjust", icon: Contrast },
	{ value: "ruler", label: "Measure Distance", icon: Ruler },
];

const IconButton = ({
	label,
	icon: Icon,
	pressed,
	onClick,
	className,
}: {
	label: string;
	icon: LucideIcon;
	pressed?: boolean;
	onClick: () => void;
	className?: string;
}) => (
	<Tooltip>
		<TooltipTrigger asChild>
			<button
				type="button"
				aria-label={label}
				aria-pressed={pressed}
				onClick={onClick}
				className={cn(
					"flex h-8 w-8 items-center justify-center rounded-[5px] text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring",
					pressed &&
						"bg-card text-foreground shadow-[0_1px_2px_hsl(220_20%_10%/0.12),0_0_0_1px_hsl(var(--border))]",
					className,
				)}
			>
				<Icon className="h-4 w-4" />
			</button>
		</TooltipTrigger>
		<TooltipContent>{label}</TooltipContent>
	</Tooltip>
);

/** Modality, mouse tool, and view actions above the panes. */
export const ViewerToolbar = ({
	viewer,
	modalities,
}: {
	viewer: ViewerState;
	modalities: string[];
}) => {
	const { modality, tool, activePane, isWide, single } = viewer;
	return (
		<div className="flex flex-wrap items-center gap-2">
			{modalities.length > 1 && (
				<Segmented
					aria-label="Modality"
					options={modalities.map((m) => ({ value: m, label: m }))}
					value={modality}
					onChange={viewer.setModality}
				/>
			)}
			<div
				role="group"
				aria-label="Mouse Tool"
				className="inline-flex h-9 items-center rounded-md border border-border bg-muted/60 p-0.5"
			>
				{TOOLS.map((t) => (
					<IconButton
						key={t.value}
						label={t.label}
						icon={t.icon}
						pressed={tool === t.value}
						onClick={() => viewer.setTool(t.value)}
					/>
				))}
			</div>
			<div className="ml-auto flex items-center gap-1">
				{viewer.hasMeasurements && (
					<IconButton
						label="Clear Measurements"
						icon={Eraser}
						onClick={viewer.clearMeasurements}
					/>
				)}
				<IconButton
					label="Reset Zoom, Pan, and Camera"
					icon={RotateCcw}
					onClick={viewer.resetViews}
				/>
				<IconButton
					label={`Save ${PANE_NAMES[activePane]} View as PNG`}
					icon={Camera}
					onClick={viewer.saveImage}
				/>
				{isWide && (
					<div
						role="group"
						aria-label="Layout"
						className="ml-1 inline-flex h-9 items-center rounded-md border border-border bg-muted/60 p-0.5"
					>
						<IconButton
							label="Four Views"
							icon={LayoutGrid}
							pressed={!single}
							onClick={() => viewer.setLayout("grid")}
						/>
						<IconButton
							label="One View"
							icon={Square}
							pressed={single}
							onClick={() => viewer.setLayout("single")}
						/>
					</div>
				)}
			</div>
		</div>
	);
};

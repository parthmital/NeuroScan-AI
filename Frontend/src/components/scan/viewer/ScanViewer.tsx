import type { ReactNode } from "react";
import { LoadError } from "@/components/layout/LoadError";
import { Segmented } from "@/components/ui/segmented";
import { cn } from "@/lib/utils";
import type { OverlayColors, Overlays } from "@/lib/types";
import { SliceView } from "./SliceView";
import { formatValue } from "./tools";
import {
	PANE_NAMES,
	PANES,
	useViewerState,
	type Pane,
} from "./use-viewer-state";
import { ViewerControls } from "./ViewerControls";
import { ViewerToolbar } from "./ViewerToolbar";
import { VolumeView } from "./VolumeView";

const PANE_OPTIONS = (["axial", "coronal", "sagittal", "3d"] as const).map(
	(value) => ({ value, label: PANE_NAMES[value] }),
);

const PaneSkeleton = ({ children }: { children?: ReactNode }) => (
	<div className="flex h-full items-center justify-center rounded-lg border border-white/10 bg-[#0a0a0a]">
		{children}
	</div>
);

interface ScanViewerProps {
	scanId: string;
	modalities: string[];
	hasSegmentation: boolean;
	overlays: Overlays;
	overlayColors: OverlayColors;
	/** Extra panels shown under the display controls. */
	aside?: ReactNode;
}

export const ScanViewer = ({
	scanId,
	modalities,
	hasSegmentation,
	overlays,
	overlayColors,
	aside,
}: ScanViewerProps) => {
	const viewer = useViewerState(scanId, modalities, hasSegmentation);
	const {
		modality,
		volumeQuery,
		volume,
		labels,
		geometries,
		crosshair,
		value,
		region,
		windowState,
		single,
		activePane,
		setActivePane,
	} = viewer;

	const renderPane = (pane: Pane) => {
		if (!volume || !crosshair || !geometries || !windowState) return null;
		const shared = {
			active: activePane === pane,
			onActivate: () => setActivePane(pane),
			maximised: single,
			onToggleMaximise: viewer.isWide
				? () => viewer.toggleMaximise(pane)
				: undefined,
			registerCapture: viewer.registerCapture[pane],
			resetToken: viewer.resetToken,
			window: windowState.window,
			invert: viewer.invert,
			overlays,
			overlayColors,
			volume,
			labels,
			crosshair,
		};
		if (pane === "3d") {
			return <VolumeView {...shared} settings={viewer.render} />;
		}
		return (
			<SliceView
				{...shared}
				geometry={geometries[pane]}
				onCrosshairChange={viewer.setCrosshair}
				onWindowChange={viewer.setWindow}
				slab={viewer.slab}
				tool={viewer.tool}
				measurement={viewer.measurements[pane]}
				onMeasurementChange={viewer.setMeasurement(pane)}
			/>
		);
	};

	const loading = volumeQuery.isPending;
	const failed = volumeQuery.isError;

	return (
		<div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_320px]">
			<div className="min-w-0 space-y-3">
				<ViewerToolbar viewer={viewer} modalities={modalities} />

				{single && (
					<Segmented
						aria-label="Visible View"
						options={PANE_OPTIONS}
						value={activePane}
						onChange={setActivePane}
						className="flex w-full [&>button]:flex-1 [&>button]:px-1.5"
					/>
				)}

				{failed ? (
					<LoadError
						title={`Could Not Load the ${modality} Volume`}
						error={volumeQuery.error}
						onRetry={() => volumeQuery.refetch()}
					/>
				) : (
					<div
						aria-busy={loading}
						className={cn("grid gap-2", single ? "grid-cols-1" : "grid-cols-2")}
					>
						{PANES.map((pane) => (
							<div
								key={pane}
								className={cn(
									"min-w-0",
									single
										? pane === activePane
											? "aspect-square sm:aspect-[4/3]"
											: "hidden"
										: "aspect-square",
								)}
							>
								{loading ? (
									<PaneSkeleton>
										{pane === activePane && (
											<div
												role="status"
												className="flex flex-col items-center gap-2"
											>
												<span className="h-5 w-5 animate-spin rounded-full border-2 border-white/60 border-t-transparent motion-reduce:animate-none" />
												<p className="font-mono text-[10px] uppercase tracking-[0.12em] text-white/60">
													Loading {modality} volume
												</p>
											</div>
										)}
									</PaneSkeleton>
								) : (
									renderPane(pane)
								)}
							</div>
						))}
					</div>
				)}

				{volume && crosshair && windowState && (
					<div className="flex flex-wrap items-center gap-x-5 gap-y-1 rounded-md border border-border bg-muted/40 px-3 py-2 font-mono text-[11px] text-muted-foreground tabular-nums">
						<dl className="contents">
							<div className="flex gap-1.5">
								<dt>Voxel</dt>
								<dd className="text-foreground">{crosshair.join(", ")}</dd>
							</div>
							<div className="flex gap-1.5">
								<dt>Position</dt>
								<dd className="text-foreground">
									{crosshair
										.map((c, axis) => (c * volume.spacing[axis]).toFixed(1))
										.join(", ")}{" "}
									mm
								</dd>
							</div>
							<div className="flex gap-1.5">
								<dt>Value</dt>
								<dd className="text-foreground">
									{value === null ? "–" : formatValue(value)}
								</dd>
							</div>
							{region && (
								<div className="flex gap-1.5">
									<dt>Region</dt>
									<dd className="text-foreground">{region}</dd>
								</div>
							)}
						</dl>
						{viewer.labelsPending && <p role="status">Loading segmentation…</p>}
						{viewer.labelsUnavailable && (
							<p role="status" className="text-warning">
								The segmentation overlay is unavailable for this modality.
							</p>
						)}
					</div>
				)}
			</div>

			<div className="space-y-6">
				{volume && windowState ? (
					<ViewerControls
						volume={volume}
						window={windowState.window}
						onWindowChange={viewer.setWindow}
						preset={windowState.preset}
						onPresetChange={viewer.applyPreset}
						invert={viewer.invert}
						onInvertChange={viewer.setInvert}
						slab={viewer.slab}
						onSlabChange={viewer.setSlab}
						render={viewer.render}
						onRenderChange={viewer.setRender}
						hasLabels={Boolean(labels)}
					/>
				) : (
					<div
						aria-hidden
						className="h-96 animate-pulse rounded-lg border border-border bg-muted/60 motion-reduce:animate-none"
					/>
				)}
				{aside}
			</div>
		</div>
	);
};

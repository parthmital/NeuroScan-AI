import {
	useCallback,
	useMemo,
	useRef,
	useState,
	useSyncExternalStore,
} from "react";
import { toast } from "sonner";
import { planeGeometry, PLANES, type Plane, type Slab } from "./slicing";
import type { Measurement, Measurements, RenderSettings, Tool } from "./tools";
import { useLabels, useVolume } from "./use-volume";
import {
	presetWindow,
	sameGrid,
	voxelIndex,
	windowBounds,
	type ContrastPreset,
	type IntensityWindow,
	type Vec3,
	type Volume,
	type WindowPreset,
} from "./volume";

export type Pane = Plane | "3d";
export const PANE_NAMES: Record<Pane, string> = {
	axial: "Axial",
	coronal: "Coronal",
	sagittal: "Sagittal",
	"3d": "3D",
};

// Reading order of the grid: axial and 3D on top, coronal and sagittal below.
export const PANES: readonly Pane[] = ["axial", "3d", "coronal", "sagittal"];

const REGION_NAMES = ["", "Whole Tumour", "Tumour Core", "Enhancing Tumour"];

const NO_MEASUREMENTS: Measurements = {
	axial: null,
	coronal: null,
	sagittal: null,
};

const DEFAULT_RENDER: Omit<RenderSettings, "threshold"> = {
	preset: "tissue",
	opacity: 0.6,
	cut: "off",
	outlines: true,
	turntable: false,
};

const WIDE_QUERY = "(min-width: 768px)";

const useIsWide = () =>
	useSyncExternalStore(
		(onChange) => {
			const query = globalThis.matchMedia?.(WIDE_QUERY);
			query?.addEventListener("change", onChange);
			return () => query?.removeEventListener("change", onChange);
		},
		() => globalThis.matchMedia?.(WIDE_QUERY).matches ?? true,
	);

/** State that resets to a default whenever the volume changes. */
const usePerVolume = <T>(
	volume: Volume | undefined,
	initial: (v: Volume) => T,
) => {
	const [state, setState] = useState<{ source: Volume; value: T } | null>(null);
	const value =
		volume && (state?.source === volume ? state.value : initial(volume));
	const set = useCallback(
		(next: T) => volume && setState({ source: volume, value: next }),
		[volume],
	);
	return [value, set] as const;
};

const autoThreshold = (volume: Volume) => {
	const { lower, upper } = windowBounds(presetWindow(volume, "auto"));
	return lower + (upper - lower) * 0.15;
};

const saveDataUrl = (url: string, filename: string) => {
	const link = document.createElement("a");
	link.href = url;
	link.download = filename;
	link.click();
};

/** Everything the scan viewer's panes, toolbar, and controls share. */
export const useViewerState = (
	scanId: string,
	modalities: string[],
	hasSegmentation: boolean,
) => {
	const [modality, setModality] = useState(modalities[0] ?? "FLAIR");
	const volumeQuery = useVolume(scanId, modality);
	const labelsQuery = useLabels(scanId, hasSegmentation);
	const volume = volumeQuery.data;
	const labels =
		volume && labelsQuery.data && sameGrid(volume, labelsQuery.data)
			? labelsQuery.data
			: null;
	const labelsMismatch = Boolean(volume && labelsQuery.data && !labels);

	const [storedCrosshair, setCrosshair] = useState<Vec3 | null>(null);
	const [windowState, setWindowState] = usePerVolume<{
		window: IntensityWindow;
		preset: ContrastPreset;
	}>(volume, (v) => ({ window: presetWindow(v, "auto"), preset: "auto" }));
	const [threshold, setThreshold] = usePerVolume(volume, autoThreshold);
	const [invert, setInvert] = useState(false);
	const [slab, setSlab] = useState<Slab>({ mode: "thin", thickness: 9 });
	const [renderSettings, setRenderSettings] = useState(DEFAULT_RENDER);
	const [tool, setTool] = useState<Tool>("crosshair");
	const [layout, setLayout] = useState<"grid" | "single">("grid");
	const [activePane, setActivePane] = useState<Pane>("axial");
	const [resetToken, setResetToken] = useState(0);
	const [measurements, setMeasurements] = useState(NO_MEASUREMENTS);
	const captures = useRef<Partial<Record<Pane, () => Promise<string>>>>({});

	const isWide = useIsWide();
	const single = layout === "single" || !isWide;

	const geometries = useMemo(
		() =>
			volume &&
			(Object.fromEntries(
				PLANES.map((plane) => [
					plane,
					planeGeometry(plane, volume.dims, volume.spacing),
				]),
			) as Record<Plane, ReturnType<typeof planeGeometry>>),
		[volume],
	);

	// Keeps the crosshair where it was when switching between same-sized modalities.
	const crosshair: Vec3 | null = volume
		? storedCrosshair &&
			storedCrosshair.every((value, axis) => value < volume.dims[axis])
			? storedCrosshair
			: (volume.dims.map((d) => Math.floor(d / 2)) as Vec3)
		: null;

	const registerCapture = useMemo(
		() =>
			Object.fromEntries(
				PANES.map((pane) => [
					pane,
					(capture: (() => Promise<string>) | null) => {
						if (capture) captures.current[pane] = capture;
						else delete captures.current[pane];
					},
				]),
			) as Record<Pane, (capture: (() => Promise<string>) | null) => void>,
		[],
	);

	const setMeasurement = useCallback(
		(plane: Plane) => (measurement: Measurement | null) =>
			setMeasurements((current) => ({ ...current, [plane]: measurement })),
		[],
	);

	const setWindow = useCallback(
		(window: IntensityWindow) => setWindowState({ window, preset: "custom" }),
		[setWindowState],
	);

	const applyPreset = (preset: WindowPreset) =>
		volume && setWindowState({ window: presetWindow(volume, preset), preset });

	const saveImage = async () => {
		const capture = captures.current[activePane];
		try {
			const url = capture && (await capture());
			if (!url) throw new Error();
			saveDataUrl(url, `${scanId}-${modality.toLowerCase()}-${activePane}.png`);
		} catch {
			toast.error("Could not save this view as an image. Try again.");
		}
	};

	const toggleMaximise = (pane: Pane) => {
		setActivePane(pane);
		setLayout(layout === "single" ? "grid" : "single");
	};

	const hasMeasurements = Object.values(measurements).some(Boolean);
	const value =
		volume && crosshair
			? volume.data[voxelIndex(volume.dims, crosshair)]
			: null;
	const region =
		labels && crosshair
			? REGION_NAMES[labels.data[voxelIndex(labels.dims, crosshair)]]
			: "";

	return {
		modality,
		setModality,
		volumeQuery,
		volume,
		labels,
		labelsPending: hasSegmentation && labelsQuery.isPending,
		labelsUnavailable: labelsMismatch || labelsQuery.isError,
		geometries,
		crosshair,
		setCrosshair,
		value,
		region,
		windowState,
		setWindow,
		applyPreset,
		invert,
		setInvert,
		slab,
		setSlab,
		render: { ...renderSettings, threshold: threshold ?? 0 },
		setRender: ({ threshold: next, ...rest }: RenderSettings) => {
			setRenderSettings(rest);
			setThreshold(next);
		},
		tool,
		setTool,
		isWide,
		single,
		setLayout,
		activePane,
		setActivePane,
		toggleMaximise,
		resetToken,
		resetViews: () => setResetToken((token) => token + 1),
		measurements,
		setMeasurement,
		clearMeasurements: () => setMeasurements(NO_MEASUREMENTS),
		hasMeasurements,
		registerCapture,
		saveImage,
	};
};

export type ViewerState = ReturnType<typeof useViewerState>;

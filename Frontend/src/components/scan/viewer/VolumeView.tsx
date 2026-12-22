import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import type { OverlayColors, Overlays } from "@/lib/types";
import { PaneFrame } from "./PaneFrame";
import { DEPTH_AXIS, PLANES } from "./slicing";
import type { RenderSettings } from "./tools";
import {
	windowBounds,
	type IntensityWindow,
	type LabelVolume,
	type Vec3,
	type Volume,
} from "./volume";
import {
	createScene,
	outlinePoints,
	unitRgb,
	type Scene,
} from "./volume-scene";

interface VolumeViewProps {
	volume: Volume;
	labels: LabelVolume | null;
	window: IntensityWindow;
	invert: boolean;
	settings: RenderSettings;
	crosshair: Vec3;
	overlays: Overlays;
	overlayColors: OverlayColors;
	resetToken: number;
	active: boolean;
	onActivate: () => void;
	maximised: boolean;
	onToggleMaximise?: () => void;
	registerCapture: (capture: (() => Promise<string>) | null) => void;
}

// Tissue stays faintly visible around the tumour for context.
const TUMOUR_CONTEXT_OPACITY = 0.06;
const TURNTABLE_DEGREES_PER_FRAME = 0.3;

export const VolumeView = ({
	volume,
	labels,
	window,
	invert,
	settings,
	crosshair,
	overlays,
	overlayColors,
	resetToken,
	active,
	onActivate,
	maximised,
	onToggleMaximise,
	registerCapture,
}: VolumeViewProps) => {
	const containerRef = useRef<HTMLDivElement>(null);
	const [scene, setScene] = useState<Scene | null>(null);
	const [error, setError] = useState<string | null>(null);
	useEffect(() => {
		const container = containerRef.current;
		if (!container) return;
		let cancelled = false;
		let built: Scene | null = null;
		createScene(container, () => cancelled)
			.then((created) => {
				if (!created) return;
				if (cancelled) {
					created.dispose();
					return;
				}
				built = created;
				setScene(created);
			})
			.catch((err: unknown) => {
				if (!cancelled) {
					setError(
						err instanceof Error
							? err.message
							: "This browser could not start the 3D renderer.",
					);
				}
			});
		return () => {
			cancelled = true;
			built?.dispose();
		};
	}, []);

	// Switching modality keeps the camera; only a differently sized volume re-frames it.
	useEffect(() => {
		if (scene?.setVolume(volume)) scene.resetCamera();
		scene?.renderWindow.render();
	}, [scene, volume]);

	useEffect(() => {
		scene?.setLabels(labels);
		scene?.renderWindow.render();
	}, [scene, labels]);

	// Tissue colour and opacity follow the shared intensity window.
	useEffect(() => {
		if (!scene) return;
		const { lower, upper } = windowBounds(window);
		const [dark, light] = invert ? [1, 0] : [0, 1];
		scene.colour.removeAllPoints();
		scene.colour.addRGBPoint(lower, dark, dark, dark);
		scene.colour.addRGBPoint(upper, light, light, light);

		const isMip = settings.preset === "mip";
		if (isMip) scene.mapper.setBlendModeToMaximumIntensity();
		else scene.mapper.setBlendModeToComposite();
		scene.property.setShade(!isMip);

		const peak =
			settings.opacity *
			(settings.preset === "tumour" ? TUMOUR_CONTEXT_OPACITY : 1);
		const start = Math.max(volume.min, settings.threshold);
		const end = Math.max(upper, start + (volume.max - volume.min) * 0.01);
		scene.opacity.removeAllPoints();
		scene.opacity.addPoint(volume.min, 0);
		if (start > volume.min) scene.opacity.addPoint(start, 0);
		scene.opacity.addPoint(end, peak);
		if (volume.max > end) scene.opacity.addPoint(volume.max, peak);
		scene.renderWindow.render();
	}, [
		scene,
		volume,
		window,
		invert,
		settings.preset,
		settings.threshold,
		settings.opacity,
	]);

	useEffect(() => {
		if (!scene) return;
		const alpha = overlays.opacity;
		scene.segColour.removeAllPoints();
		scene.segColour.addRGBPoint(0, 0, 0, 0);
		scene.segOpacity.removeAllPoints();
		scene.segOpacity.addPoint(0, 0);
		(["wt", "tc", "et"] as const).forEach((region, index) => {
			scene.segColour.addRGBPoint(index + 1, ...unitRgb(overlayColors[region]));
			scene.segOpacity.addPoint(index + 1, overlays[region] ? alpha : 0);
		});
		scene.renderWindow.render();
	}, [scene, overlays, overlayColors]);

	// Cutting at the crosshair removes the far side of the chosen plane.
	useEffect(() => {
		if (!scene) return;
		for (const mapper of [scene.mapper, scene.segMapper]) {
			mapper.removeAllClippingPlanes();
			if (settings.cut !== "off") {
				const axis = DEPTH_AXIS[settings.cut];
				const origin: Vec3 = [0, 0, 0];
				const normal: Vec3 = [0, 0, 0];
				origin[axis] = crosshair[axis] * volume.spacing[axis];
				normal[axis] = -1;
				mapper.addClippingPlane(scene.newPlane(origin, normal));
			}
		}
		scene.renderWindow.render();
	}, [scene, settings.cut, crosshair, volume]);

	useEffect(() => {
		if (!scene) return;
		for (const plane of PLANES) {
			const { actor, polyData } = scene.outlines[plane];
			polyData.getPoints().setData(outlinePoints(plane, crosshair, volume), 3);
			polyData.modified();
			actor.setVisibility(settings.outlines);
		}
		scene.renderWindow.render();
	}, [scene, settings.outlines, crosshair, volume]);

	useEffect(() => {
		if (!scene || !settings.turntable) return;
		let frame = requestAnimationFrame(function spin() {
			scene.renderer.getActiveCamera().azimuth(TURNTABLE_DEGREES_PER_FRAME);
			scene.renderer.resetCameraClippingRange();
			scene.renderWindow.render();
			frame = requestAnimationFrame(spin);
		});
		return () => cancelAnimationFrame(frame);
	}, [scene, settings.turntable]);

	const handledReset = useRef(resetToken);
	useEffect(() => {
		if (!scene || handledReset.current === resetToken) return;
		handledReset.current = resetToken;
		scene.resetCamera();
	}, [scene, resetToken]);

	useEffect(() => {
		if (!scene) return;
		registerCapture(async () => {
			const [image] = scene.renderWindow.captureImages("image/png");
			return image;
		});
		return () => registerCapture(null);
	}, [scene, registerCapture]);

	const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
		if (!scene) return;
		const camera = scene.renderer.getActiveCamera();
		const actions: Record<string, () => void> = {
			ArrowLeft: () => camera.azimuth(-10),
			ArrowRight: () => camera.azimuth(10),
			ArrowUp: () => camera.elevation(10),
			ArrowDown: () => camera.elevation(-10),
			"+": () => camera.dolly(1.2),
			"=": () => camera.dolly(1.2),
			"-": () => camera.dolly(1 / 1.2),
		};
		if (event.key === "0") {
			event.preventDefault();
			scene.resetCamera();
			return;
		}
		const action = actions[event.key];
		if (!action) return;
		event.preventDefault();
		action();
		camera.orthogonalizeViewUp();
		scene.renderer.resetCameraClippingRange();
		scene.renderWindow.render();
	};

	return (
		<PaneFrame
			title="3D"
			colour="#a1a1aa"
			active={active}
			maximised={maximised}
			onToggleMaximise={onToggleMaximise}
			info={
				<span className="truncate">
					{settings.preset === "mip"
						? "MIP"
						: settings.preset === "tumour"
							? "Tumour"
							: "Tissue"}
				</span>
			}
			footer={
				<p className="truncate font-mono text-[10.5px] text-white/50">
					Drag to rotate · scroll to zoom
				</p>
			}
		>
			<div
				ref={containerRef}
				tabIndex={0}
				role="application"
				aria-label="3D volume rendering. Drag or use arrow keys to rotate, plus and minus to zoom, 0 resets the camera."
				onPointerDown={onActivate}
				onFocus={onActivate}
				onKeyDown={onKeyDown}
				className="absolute inset-0 touch-none outline-hidden"
			/>
			{!scene && !error && (
				<div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2">
					<span className="h-5 w-5 animate-spin rounded-full border-2 border-white/60 border-t-transparent motion-reduce:animate-none" />
					<p className="font-mono text-[10px] uppercase tracking-[0.12em] text-white/60">
						Preparing 3D View
					</p>
				</div>
			)}
			{error && (
				<div
					role="alert"
					className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 bg-[#0a0a0a] px-6 text-center"
				>
					<p className="text-[13px] font-medium text-white/85">
						3D view unavailable
					</p>
					<p className="max-w-xs text-xs text-white/55">
						{error} The slice views still work.
					</p>
				</div>
			)}
		</PaneFrame>
	);
};

import {
	PLANE_COLOURS,
	planeOfAxis,
	voxelToScreen,
	type PlaneGeometry,
} from "./slicing";
import {
	measurementLength,
	type Measurement,
	type ViewTransform,
} from "./tools";
import type { Vec3 } from "./volume";

// Leaves a little room around the image so edge labels never cover anatomy.
const FIT_MARGIN = 0.92;
const VIEWPORT_BG = "#0a0a0a";
// Crosshair lines stop short of their crossing so the voxel under it stays visible.
const CROSSHAIR_GAP = 10;

export interface Size {
	width: number;
	height: number;
}

export const layoutImage = (
	geometry: PlaneGeometry,
	size: Size,
	view: ViewTransform,
) => {
	const widthMm = geometry.cols * geometry.pixel[0];
	const heightMm = geometry.rows * geometry.pixel[1];
	const fit =
		Math.min(size.width / widthMm, size.height / heightMm) * FIT_MARGIN;
	const pxPerMm = fit * view.zoom;
	const width = widthMm * pxPerMm;
	const height = heightMm * pxPerMm;
	return {
		pxPerMm,
		width,
		height,
		left: (size.width - width) / 2 + view.panX,
		top: (size.height - height) / 2 + view.panY,
		colPx: geometry.pixel[0] * pxPerMm,
		rowPx: geometry.pixel[1] * pxPerMm,
	};
};

type Layout = ReturnType<typeof layoutImage>;

const drawCrosshair = (
	ctx: CanvasRenderingContext2D,
	geometry: PlaneGeometry,
	layout: Layout,
	size: Size,
	crosshair: Vec3,
) => {
	const [col, row] = voxelToScreen(geometry, crosshair);
	const x = Math.round(layout.left + (col + 0.5) * layout.colPx) + 0.5;
	const y = Math.round(layout.top + (row + 0.5) * layout.rowPx) + 0.5;
	ctx.lineWidth = 1;
	ctx.globalAlpha = 0.9;
	// The vertical line is the plane that cuts across screen columns, and vice versa.
	ctx.strokeStyle = PLANE_COLOURS[planeOfAxis(geometry.colAxis)];
	ctx.beginPath();
	ctx.moveTo(x, 0);
	ctx.lineTo(x, y - CROSSHAIR_GAP);
	ctx.moveTo(x, y + CROSSHAIR_GAP);
	ctx.lineTo(x, size.height);
	ctx.stroke();
	ctx.strokeStyle = PLANE_COLOURS[planeOfAxis(geometry.rowAxis)];
	ctx.beginPath();
	ctx.moveTo(0, y);
	ctx.lineTo(x - CROSSHAIR_GAP, y);
	ctx.moveTo(x + CROSSHAIR_GAP, y);
	ctx.lineTo(size.width, y);
	ctx.stroke();
	ctx.globalAlpha = 1;
};

const drawMeasurement = (
	ctx: CanvasRenderingContext2D,
	geometry: PlaneGeometry,
	layout: Layout,
	measurement: Measurement,
) => {
	const toScreen = ([c, r]: [number, number]) =>
		[layout.left + c * layout.colPx, layout.top + r * layout.rowPx] as const;
	const [x1, y1] = toScreen(measurement.from);
	const [x2, y2] = toScreen(measurement.to);
	ctx.strokeStyle = "#fde047";
	ctx.fillStyle = "#fde047";
	ctx.lineWidth = 1.5;
	ctx.beginPath();
	ctx.moveTo(x1, y1);
	ctx.lineTo(x2, y2);
	ctx.stroke();
	for (const [x, y] of [
		[x1, y1],
		[x2, y2],
	]) {
		ctx.beginPath();
		ctx.arc(x, y, 3, 0, Math.PI * 2);
		ctx.fill();
	}
	const label = `${measurementLength(measurement, geometry.pixel).toFixed(1)} mm`;
	ctx.font = "500 11px 'IBM Plex Mono', ui-monospace, monospace";
	const textWidth = ctx.measureText(label).width;
	const lx = (x1 + x2) / 2 + 8;
	const ly = (y1 + y2) / 2 - 8;
	ctx.fillStyle = "rgba(0, 0, 0, 0.75)";
	ctx.fillRect(lx - 4, ly - 12, textWidth + 8, 17);
	ctx.fillStyle = "#fde047";
	ctx.fillText(label, lx, ly);
};

/** Paints one slice pane: image, crosshair, and measurement, at the screen's pixel density. */
export const drawSlice = (
	ctx: CanvasRenderingContext2D,
	{
		geometry,
		size,
		layout,
		image,
		crosshair,
		measurement,
	}: {
		geometry: PlaneGeometry;
		size: Size;
		layout: Layout;
		image: HTMLCanvasElement;
		crosshair: Vec3;
		measurement: Measurement | null;
	},
) => {
	const { canvas } = ctx;
	const dpr = globalThis.devicePixelRatio || 1;
	const width = Math.round(size.width * dpr);
	const height = Math.round(size.height * dpr);
	if (canvas.width !== width || canvas.height !== height) {
		canvas.width = width;
		canvas.height = height;
	}
	ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
	ctx.fillStyle = VIEWPORT_BG;
	ctx.fillRect(0, 0, size.width, size.height);
	// Smooth when shrinking or mildly enlarging; show true voxels when zoomed in.
	ctx.imageSmoothingEnabled = layout.colPx < 4;
	ctx.imageSmoothingQuality = "high";
	ctx.drawImage(image, layout.left, layout.top, layout.width, layout.height);
	drawCrosshair(ctx, geometry, layout, size, crosshair);
	if (measurement) drawMeasurement(ctx, geometry, layout, measurement);
};

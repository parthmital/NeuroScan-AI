/* eslint-disable @typescript-eslint/no-explicit-any -- vtk.js ships no usable types for these dynamic imports */
import { parseHex } from "@/lib/color";
import { DEPTH_AXIS, PLANE_COLOURS, PLANES, type Plane } from "./slicing";
import type { LabelVolume, Vec3, Volume } from "./volume";

const BACKGROUND: [number, number, number] = [10 / 255, 10 / 255, 10 / 255];

export const unitRgb = (hex: string): Vec3 => {
	const { r, g, b } = parseHex(hex);
	return [r / 255, g / 255, b / 255];
};

export interface Scene {
	renderer: any;
	renderWindow: any;
	mapper: any;
	property: any;
	colour: any;
	opacity: any;
	segMapper: any;
	segColour: any;
	segOpacity: any;
	outlines: Record<Plane, { actor: any; polyData: any }>;
	newPlane: (origin: Vec3, normal: Vec3) => any;
	/** Shows a volume; returns true when its size differs from the previous one. */
	setVolume: (volume: Volume) => boolean;
	setLabels: (labels: LabelVolume | null) => void;
	resetCamera: () => void;
	dispose: () => void;
}

/** Corners of the rectangle where a plane cuts the volume's bounding box, in mm. */
export const outlinePoints = (
	plane: Plane,
	crosshair: Vec3,
	volume: Volume,
) => {
	const extent = volume.dims.map((d, axis) => (d - 1) * volume.spacing[axis]);
	const axis = DEPTH_AXIS[plane];
	const [u, v] = [0, 1, 2].filter((a) => a !== axis);
	const points = new Float32Array(12);
	[
		[0, 0],
		[1, 0],
		[1, 1],
		[0, 1],
	].forEach(([a, b], corner) => {
		points[corner * 3 + axis] = crosshair[axis] * volume.spacing[axis];
		points[corner * 3 + u] = a * extent[u];
		points[corner * 3 + v] = b * extent[v];
	});
	return points;
};

/**
 * Builds the renderer once; volumes are swapped in later. Returns null when the view went
 * away while vtk.js was loading, so no WebGL context is created for nothing.
 */
export const createScene = async (
	container: HTMLDivElement,
	isCancelled: () => boolean,
): Promise<Scene | null> => {
	const [
		{ default: vtkGenericRenderWindow },
		{ default: vtkVolume },
		{ default: vtkVolumeMapper },
		{ default: vtkColorTransferFunction },
		{ default: vtkPiecewiseFunction },
		{ default: vtkImageData },
		{ default: vtkDataArray },
		{ default: vtkInteractorStyleTrackballCamera },
		{ default: vtkPlane },
		{ default: vtkPolyData },
		{ default: vtkActor },
		{ default: vtkMapper },
		{ default: vtkAnnotatedCubeActor },
		{ default: vtkOrientationMarkerWidget },
	] = await Promise.all([
		import("@kitware/vtk.js/Rendering/Misc/GenericRenderWindow"),
		import("@kitware/vtk.js/Rendering/Core/Volume"),
		import("@kitware/vtk.js/Rendering/Core/VolumeMapper"),
		import("@kitware/vtk.js/Rendering/Core/ColorTransferFunction"),
		import("@kitware/vtk.js/Common/DataModel/PiecewiseFunction"),
		import("@kitware/vtk.js/Common/DataModel/ImageData"),
		import("@kitware/vtk.js/Common/Core/DataArray"),
		import("@kitware/vtk.js/Interaction/Style/InteractorStyleTrackballCamera"),
		import("@kitware/vtk.js/Common/DataModel/Plane"),
		import("@kitware/vtk.js/Common/DataModel/PolyData"),
		import("@kitware/vtk.js/Rendering/Core/Actor"),
		import("@kitware/vtk.js/Rendering/Core/Mapper"),
		import("@kitware/vtk.js/Rendering/Core/AnnotatedCubeActor"),
		import("@kitware/vtk.js/Interaction/Widgets/OrientationMarkerWidget"),
		// Register the OpenGL implementations of the classes above.
		import("@kitware/vtk.js/Rendering/Profiles/Volume"),
		import("@kitware/vtk.js/Rendering/Profiles/Geometry"),
	]);
	if (isCancelled()) return null;

	const grw = vtkGenericRenderWindow.newInstance({ background: BACKGROUND });
	grw.setContainer(container);
	grw.resize();
	const renderer = grw.getRenderer();
	const renderWindow = grw.getRenderWindow();
	const interactor = renderWindow.getInteractor();
	if (!interactor) {
		grw.delete();
		throw new Error("This browser could not start the 3D renderer.");
	}
	interactor.setInteractorStyle(
		vtkInteractorStyleTrackballCamera.newInstance(),
	);

	let current: Volume | null = null;

	const imageOf = (
		source: { dims: Vec3; spacing: Vec3 },
		values: Float32Array | Uint8Array,
	) => {
		const image = vtkImageData.newInstance();
		image.setDimensions(source.dims);
		image.setSpacing(source.spacing);
		image.getPointData().setScalars(
			vtkDataArray.newInstance({
				name: "Scalars",
				values,
				numberOfComponents: 1,
			}),
		);
		return image;
	};

	const mapper = vtkVolumeMapper.newInstance();
	mapper.setSampleDistance(0.7);
	mapper.setAutoAdjustSampleDistances(true);
	const actor = vtkVolume.newInstance();
	actor.setMapper(mapper);
	const colour = vtkColorTransferFunction.newInstance();
	const opacity = vtkPiecewiseFunction.newInstance();
	const property = actor.getProperty();
	property.setRGBTransferFunction(0, colour);
	property.setScalarOpacity(0, opacity);
	property.setInterpolationTypeToLinear();
	property.setAmbient(0.2);
	property.setDiffuse(0.7);
	property.setSpecular(0.3);
	renderer.addVolume(actor);

	const segMapper = vtkVolumeMapper.newInstance();
	segMapper.setSampleDistance(0.7);
	segMapper.setAutoAdjustSampleDistances(true);
	const segColour = vtkColorTransferFunction.newInstance();
	const segOpacity = vtkPiecewiseFunction.newInstance();
	const segActor = vtkVolume.newInstance();
	segActor.setMapper(segMapper);
	const segProperty = segActor.getProperty();
	segProperty.setRGBTransferFunction(0, segColour);
	segProperty.setScalarOpacity(0, segOpacity);
	// Labels are categories: never blend between them.
	segProperty.setInterpolationTypeToNearest();
	segProperty.setShade(false);

	const outlines = Object.fromEntries(
		PLANES.map((plane) => {
			const polyData = vtkPolyData.newInstance();
			// Positioned once a volume and crosshair arrive.
			polyData.getPoints().setData(new Float32Array(12), 3);
			polyData.getLines().setData(Uint32Array.from([5, 0, 1, 2, 3, 0]));
			const lineMapper = vtkMapper.newInstance();
			lineMapper.setInputData(polyData);
			const lineActor = vtkActor.newInstance();
			lineActor.setMapper(lineMapper);
			lineActor.getProperty().setColor(...unitRgb(PLANE_COLOURS[plane]));
			lineActor.getProperty().setLineWidth(2);
			renderer.addActor(lineActor);
			return [plane, { actor: lineActor, polyData }];
		}),
	) as Scene["outlines"];

	// Anatomical labels follow the 2D views: +x is the patient's left, +y posterior, +z superior.
	// Face rotations are vtk.js's LPS preset, which keeps text upright with z pointing up.
	// Everything is passed up front: each later style change redraws all six faces.
	// `defaultStyle` is a supported initial value that vtk.js's typings leave out.
	const cube = vtkAnnotatedCubeActor.newInstance({
		defaultStyle: {
			fontStyle: "bold",
			fontFamily: "IBM Plex Sans, Arial, sans-serif",
			fontColor: "#f4f4f5",
			faceColor: "#3f3f46",
			edgeThickness: 0.06,
			edgeColor: "#71717a",
			resolution: 256,
			// This style replaces vtk.js's default rather than merging, so keep its font scale.
			fontSizeScale: (resolution: number) => resolution / 1.8,
		},
		xPlusFaceProperty: { text: "L", faceRotation: 90 },
		xMinusFaceProperty: { text: "R", faceRotation: -90 },
		yPlusFaceProperty: { text: "P", faceRotation: 180 },
		yMinusFaceProperty: { text: "A", faceRotation: 0 },
		zPlusFaceProperty: { text: "S", faceRotation: 0 },
		zMinusFaceProperty: { text: "I", faceRotation: 180 },
	} as any);
	const marker = vtkOrientationMarkerWidget.newInstance({
		actor: cube,
		interactor,
	});
	marker.setEnabled(true);
	marker.setViewportCorner(vtkOrientationMarkerWidget.Corners.BOTTOM_LEFT);
	marker.setViewportSize(0.16);
	marker.setMinPixelSize(68);
	marker.setMaxPixelSize(104);

	const resetCamera = () => {
		if (!current) return;
		const camera = renderer.getActiveCamera();
		const { dims, spacing } = current;
		const centre = dims.map((d, axis) => ((d - 1) * spacing[axis]) / 2);
		// The marker re-fits its own camera on every change, and the half-updated camera in
		// between can have its view-up along the view direction; pause it until done.
		marker.setEnabled(false);
		// Seen from the front (-y is anterior), turned and raised a little so it reads as 3D.
		camera.setFocalPoint(centre[0], centre[1], centre[2]);
		camera.setPosition(centre[0], centre[1] - 1, centre[2]);
		camera.setViewUp(0, 0, 1);
		renderer.resetCamera();
		camera.azimuth(-35);
		camera.elevation(18);
		camera.orthogonalizeViewUp();
		renderer.resetCameraClippingRange();
		marker.setEnabled(true);
		renderWindow.render();
	};

	const sameGeometry = (a: Volume, b: Volume) =>
		a.dims.every((d, axis) => d === b.dims[axis]) &&
		a.spacing.every((s, axis) => s === b.spacing[axis]);

	const setVolume = (volume: Volume) => {
		const resized = !current || !sameGeometry(current, volume);
		current = volume;
		mapper.setInputData(imageOf(volume, volume.data));
		return resized;
	};

	let hasLabels = false;
	const setLabels = (labels: LabelVolume | null) => {
		if (labels && current) {
			segMapper.setInputData(imageOf(current, labels.data));
			if (!hasLabels) renderer.addVolume(segActor);
		} else if (hasLabels) {
			renderer.removeVolume(segActor);
		}
		hasLabels = Boolean(labels && current);
	};

	const observer = new ResizeObserver(() => {
		// A hidden pane has no size, and WebGL cannot draw to an empty buffer.
		if (!container.clientWidth || !container.clientHeight) return;
		grw.resize();
		renderWindow.render();
	});
	observer.observe(container);

	return {
		renderer,
		renderWindow,
		mapper,
		property,
		colour,
		opacity,
		segMapper,
		segColour,
		segOpacity,
		outlines,
		newPlane: (origin, normal) => vtkPlane.newInstance({ origin, normal }),
		setVolume,
		setLabels,
		resetCamera,
		dispose: () => {
			observer.disconnect();
			marker.setEnabled(false);
			marker.delete();
			grw.delete();
		},
	};
};

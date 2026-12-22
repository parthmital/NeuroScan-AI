import * as React from "react";
import * as SliderPrimitive from "@radix-ui/react-slider";

import { cn } from "@/lib/utils";

const Slider = React.forwardRef<
	React.ElementRef<typeof SliderPrimitive.Root>,
	React.ComponentPropsWithoutRef<typeof SliderPrimitive.Root>
>(
	(
		{
			className,
			"aria-label": ariaLabel,
			"aria-valuetext": ariaValueText,
			...props
		},
		ref,
	) => (
		<SliderPrimitive.Root
			ref={ref}
			className={cn(
				"relative flex w-full touch-none select-none items-center data-disabled:opacity-50",
				className,
			)}
			{...props}
		>
			<SliderPrimitive.Track className="relative h-1 w-full grow overflow-hidden rounded-full bg-input">
				<SliderPrimitive.Range className="absolute h-full bg-medical" />
			</SliderPrimitive.Track>
			{/* The thumb has the slider role, so it carries the name and value text. */}
			<SliderPrimitive.Thumb
				aria-label={ariaLabel}
				aria-valuetext={ariaValueText}
				className="block h-4 w-4 rounded-full border border-foreground/15 bg-white shadow-[0_1px_3px_hsl(220_20%_10%/0.3)] transition-shadow hover:ring-4 hover:ring-medical/15 focus-visible:outline-hidden focus-visible:ring-4 focus-visible:ring-medical/25"
			/>
		</SliderPrimitive.Root>
	),
);
Slider.displayName = SliderPrimitive.Root.displayName;

export { Slider };

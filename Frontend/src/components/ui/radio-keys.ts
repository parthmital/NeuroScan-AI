import type { KeyboardEvent } from "react";

const STEPS: Record<string, number> = {
	ArrowRight: 1,
	ArrowDown: 1,
	ArrowLeft: -1,
	ArrowUp: -1,
};

/** Arrow, Home, and End keys for a `radiogroup` of buttons: moves focus and selects. */
export const onRadioGroupKeyDown = (event: KeyboardEvent<HTMLElement>) => {
	const radios = [
		...event.currentTarget.querySelectorAll<HTMLElement>('[role="radio"]'),
	];
	const index = radios.indexOf(event.target as HTMLElement);
	if (index < 0) return;
	let next: number;
	if (event.key === "Home") next = 0;
	else if (event.key === "End") next = radios.length - 1;
	else if (event.key in STEPS) {
		next = (index + STEPS[event.key] + radios.length) % radios.length;
	} else return;
	event.preventDefault();
	radios[next].focus();
	radios[next].click();
};

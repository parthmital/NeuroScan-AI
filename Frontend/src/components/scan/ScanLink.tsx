import { Link } from "react-router-dom";
import { cn } from "@/lib/utils";
import type { MRIScan } from "@/lib/types";

/** The patient name as a link to the scan, so rows also work by keyboard and in a new tab. */
export const ScanLink = ({
	scan,
	className,
}: {
	scan: MRIScan;
	className?: string;
}) => (
	<Link
		to={`/scan/${scan.id}`}
		// The surrounding row navigates on click too.
		onClick={(event) => event.stopPropagation()}
		className={cn(
			"rounded-sm text-[13px] font-medium text-foreground underline-offset-4 hover:underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring",
			className,
		)}
	>
		{scan.patientName}
	</Link>
);

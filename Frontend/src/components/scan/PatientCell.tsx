import { TableCell } from "@/components/ui/table";
import { ScanLink } from "./ScanLink";
import type { MRIScan } from "@/lib/types";

export const PatientCell = ({ scan }: { scan: MRIScan }) => (
	<TableCell className="pl-5">
		<ScanLink
			scan={scan}
			className="block max-w-[140px] truncate sm:max-w-[240px]"
		/>
		<p className="font-mono text-[11px] text-muted-foreground">
			{scan.patientId}
		</p>
	</TableCell>
);

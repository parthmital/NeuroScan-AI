import { useEffect } from "react";
import { APP_CONFIG } from "@/lib/config";

/** Names the browser tab after the screen. Never pass patient details: titles reach history. */
export const usePageTitle = (title: string) => {
	useEffect(() => {
		document.title = `${title} | ${APP_CONFIG.appName}`;
	}, [title]);
};

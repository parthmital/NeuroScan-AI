import React, { useCallback, useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { authApi, setUnauthorizedHandler } from "@/lib/api";
import type { User } from "@/lib/types";
import { AuthContext } from "./auth-context";

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({
	children,
}) => {
	const [user, setUserState] = useState<User | null>(null);
	const [isLoading, setIsLoading] = useState(true);
	const queryClient = useQueryClient();

	const clearSession = useCallback(() => {
		setUserState(null);
		queryClient.clear();
	}, [queryClient]);

	useEffect(() => {
		// Earlier versions kept the bearer token in localStorage; remove any leftovers.
		try {
			localStorage.removeItem("token");
			localStorage.removeItem("user");
		} catch {
			// Storage may be unavailable.
		}
		setUnauthorizedHandler(clearSession);
		authApi
			.me()
			.then(setUserState)
			.catch(() => setUserState(null))
			.finally(() => setIsLoading(false));
	}, [clearSession]);

	const login = async (username: string, password: string, otp?: string) => {
		const result = await authApi.login(username, password, otp);
		if (result.status === "ok") setUserState(result.user);
		return result;
	};

	const register = async (data: Parameters<typeof authApi.register>[0]) => {
		const created = await authApi.register(data);
		setUserState(created);
		return created;
	};

	const logout = async () => {
		try {
			await authApi.logout();
			clearSession();
		} catch {
			// The cookie is still valid, so showing the sign-in page would be misleading.
			toast.error(
				"Could not sign you out. Check your connection, then try again.",
			);
		}
	};

	return (
		<AuthContext.Provider
			value={{
				user,
				isAuthenticated: user !== null,
				isLoading,
				login,
				register,
				logout,
				setUser: setUserState,
			}}
		>
			{children}
		</AuthContext.Provider>
	);
};

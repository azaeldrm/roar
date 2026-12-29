// Minimal peer declarations used only when type-checking/building Roar standalone (excluded from npm package `files`).
declare module "expo-modules-core" {
  export type EventSubscription = { remove(): void };
  export function requireNativeModule<T = Record<string, unknown>>(moduleName: string): T;
  export function requireOptionalNativeModule<T = Record<string, unknown>>(moduleName: string): T | null;
}

declare module "react-native" {
  export const Linking: {
    openSettings(): Promise<void>;
  };
  export const PermissionsAndroid: {
    PERMISSIONS: { RECORD_AUDIO: string };
    RESULTS: { GRANTED: string; DENIED: string; NEVER_ASK_AGAIN: string };
    check(permission: string): Promise<boolean>;
    request(permission: string): Promise<string>;
  };
}

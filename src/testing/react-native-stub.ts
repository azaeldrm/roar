// Minimal react-native stub for running Roar's standalone Node/Jest unit tests.
export const Linking = {
  openSettings: jest.fn(async () => {}),
};

export const PermissionsAndroid = {
  PERMISSIONS: { RECORD_AUDIO: "android.permission.RECORD_AUDIO" },
  RESULTS: { GRANTED: "granted", DENIED: "denied", NEVER_ASK_AGAIN: "never_ask_again" },
  check: jest.fn(async () => true),
  request: jest.fn(async () => "granted"),
};

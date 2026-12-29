import type { CustomModel, CustomModelId, ModelGpuBackend } from "./native";

/** Normalized custom model entry held in memory while registered with the active Roar instance. */
export type RegisteredModel<M extends CustomModelId = CustomModelId> = CustomModel<M> & {
  readonly name: string;
  readonly hints: boolean;
  readonly strict: boolean;
  readonly npu: boolean;
  readonly gpu: ModelGpuBackend;
};

const customModels = new Map<string, RegisteredModel>();

export function setRegisteredModel(model: RegisteredModel): void {
  customModels.set(model.id, model);
}

export function deleteRegisteredModel(id: string): void {
  customModels.delete(id);
}

export function getRegisteredModel(id: string): RegisteredModel | undefined {
  return customModels.get(id);
}

export function listRegisteredModels(): RegisteredModel[] {
  return [...customModels.values()].map((m) => ({ ...m }));
}

export function clearRegisteredModels(): void {
  customModels.clear();
}

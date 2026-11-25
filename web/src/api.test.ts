import { describe, expect, it } from "vitest";
import { splitCitations } from "./api";

describe("splitCitations", () => {
  it("separates text and citation numbers", () => {
    expect(splitCitations("Son 45.000 pesos [1]. También [2][3].")).toEqual([
      { kind: "text", text: "Son 45.000 pesos " },
      { kind: "cite", number: 1 },
      { kind: "text", text: ". También " },
      { kind: "cite", number: 2 },
      { kind: "cite", number: 3 },
      { kind: "text", text: "." },
    ]);
  });

  it("returns plain text when there are no citations", () => {
    expect(splitCitations("Sin fuentes")).toEqual([{ kind: "text", text: "Sin fuentes" }]);
  });
});

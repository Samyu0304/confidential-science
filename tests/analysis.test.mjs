import test from "node:test";
import assert from "node:assert/strict";
import {
  interpret,
  parse,
  paired,
  execute,
  programs,
} from "../halo/web/analysis.js";
const almost = (x, y) => assert.ok(Math.abs(x - y) < 1e-10, x + " vs " + y);
test("CSV, tabs, quoted headers and incomplete rows", () => {
  const d = parse(
    '\uFEFF"Before, x",After,comment\r\n1,3,"hi ""Jo"""\r\n2,4,"multi\nline"\r\n,3,quux',
  );
  assert.deepEqual(d.headers, ["Before, x", "After", "comment"]);
  assert.deepEqual(paired(d, { x: 0, y: 1, method: "change" }), {
    x: [1, 2],
    y: [3, 4],
    excluded: 1,
  });
  assert.deepEqual(
    parse("x\ty\n.1\t-2\n.2\t3e4").columns[1].values,
    [-2, 30000],
  );
  for (const bad of ["a,a\n1,2\n3,4", "x,y\n1,2\n3", 'a\n"2\n3', "a\nfoo\nbar"])
    assert.throws(() => parse(bad));
});
test("question matching and order", () => {
  const d = parse("Plant height (cm),Water (ml)\n1,3\n2,5");
  const plan = { method: "regression", x: 1, y: 0 };
  assert.deepEqual(
    interpret("Predict plant height from water", d.columns),
    plan,
  );
  assert.deepEqual(interpret("Try Spearman", d.columns, plan), {
    ...plan,
    method: "spearman",
  });
  assert.equal(interpret("What is the best forecast?", d.columns), null);
  assert.equal(interpret("Compare variance", d.columns), null);
});
test("reference values, including tied ranks", () => {
  const x = [1, 2, 3, 4],
    y = [3, 5, 7, 9];
  almost(execute("pearson", x, y).r, 1);
  almost(
    execute("spearman", [1, 1, 3, 4], [8, 6, 4, 2]).rho,
    -0.9486832980505139,
  );
  almost(execute("regression", x, y).slope, 2);
  almost(execute("regression", x, y).intercept, 1);
  assert.equal(execute("change", x, y).mean, 3.5);
  assert.equal(execute("summary", x).median, 2.5);
  almost(execute("summary", x).sd, Math.sqrt(5 / 3));
  assert.throws(() => execute("pearson", [1, 1], [2, 3]));
});
test("remote programs have a bounded vocabulary and must match reference values", () => {
  for (const method in programs)
    assert.deepEqual(
      execute(method, [1, 2, 3], [1, 2, 4], structuredClone(programs[method])),
      execute(method, [1, 2, 3], [1, 2, 4]),
    );
  for (const code of [
    { r: ["constructor", "x"] },
    { r: ["mean", "x"] },
    { r: ["rank", "y"] },
    { r: "z" },
    {},
  ]) {
    assert.throws(() => execute("pearson", [1, 2, 3], [1, 2, 4], code));
  }
});

test("avoid substring matches and unrecognised columns in follow-ups", () => {
  const columns = [{ name: "age" }, { name: "height" }];
  assert.equal(interpret("correlate dosage and height", columns), null);
  assert.equal(
    interpret("correlate apples and oranges", columns, {
      method: "pearson",
      x: 0,
      y: 1,
    }),
    null,
  );
});
import { pearsonP } from "../halo/web/analysis.js";
test("two-sided Pearson null tails agree with SciPy including the rounded blog example", () => {
  for (const [n, r, p] of [
    [26, 0.3, 0.13648283179242585],
    [4, 0.5, 0.5],
    [7, -0.63, 0.1294089360510528],
    [100, 0.19, 0.058304940822611624],
    [48, 0.7833, 4.695251692414427e-11],
    [50000, 0.011, 0.013905796502378533],
  ]) {
    almost(pearsonP(r, n) / p, 1);
  }
  assert.equal(pearsonP(1, 2), null);
  assert.equal(pearsonP(-1, 3), 0);
  assert.equal(pearsonP(0, 50), 1);
});

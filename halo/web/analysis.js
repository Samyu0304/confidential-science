// The same constrained expression language runs built-in and provider programs.
// No source strings, dynamic property access, file operations or callbacks.
export const methods = {
  pearson: "Pearson correlation",
  spearman: "Spearman correlation",
  regression: "Linear regression",
  change: "Paired change",
  summary: "Summary statistics",
};
const subtract = ["sub", "y", "x"];
const correlation = (a, b) => [
  "div",
  ["cov", a, b],
  ["mul", ["sd", a], ["sd", b]],
];
const slope = ["div", ["cov", "x", "y"], ["mul", ["sd", "x"], ["sd", "x"]]];
export const programs = {
  pearson: { r: correlation("x", "y") },
  spearman: { rho: correlation(["rank", "x"], ["rank", "y"]) },
  regression: {
    slope,
    intercept: ["sub", ["mean", "y"], ["mul", slope, ["mean", "x"]]],
  },
  change: { mean: ["mean", subtract], sd: ["sd", subtract] },
  summary: {
    mean: ["mean", "x"],
    median: ["median", "x"],
    sd: ["sd", "x"],
    min: ["min", "x"],
    max: ["max", "x"],
  },
};

const fail = (message) => {
  throw new Error(message);
};
const mean = (a) => a.reduce((s, n) => s + n, 0) / a.length;
const cov = (a, b) => {
  const x = mean(a),
    y = mean(b);
  return (
    a.reduce((sum, v, i) => sum + (v - x) * (b[i] - y), 0) / (a.length - 1)
  );
};
function ranks(a) {
  const order = a.map((_, i) => i).sort((i, j) => a[i] - a[j]),
    out = [];
  for (let i = 0, j; i < a.length; i = j) {
    j = i + 1;
    while (j < a.length && a[order[j]] === a[order[i]]) j++;
    for (let k = i; k < j; k++) out[order[k]] = (i + 1 + j) / 2;
  }
  return out;
}
const unary = {
  mean,
  rank: ranks,
  sd: (a) => Math.sqrt(cov(a, a)),
  median: (a) => {
    const b = [...a].sort((x, y) => x - y);
    return (
      (b[Math.floor(a.length / 2)] + b[Math.floor((a.length - 1) / 2)]) / 2
    );
  },
  min: (a) => a.reduce((x, y) => Math.min(x, y)),
  max: (a) => a.reduce((x, y) => Math.max(x, y)),
};
const binary = {
  add: (a, b) => a + b,
  sub: (a, b) => a - b,
  mul: (a, b) => a * b,
  div: (a, b) => a / b,
};
const invalid = () =>
  fail("Invalid program. Nothing was executed as source code.");
function evaluate(code, x, y) {
  let budget = 120;
  function visit(expr, depth = 0) {
    if (--budget < 0 || depth > 12) invalid();
    if (expr === "x") return x;
    if (expr === "y" && y) return y;
    if (!Array.isArray(expr) || typeof expr[0] !== "string") invalid();
    const op = expr[0],
      a = visit(expr[1], depth + 1);
    if (Object.hasOwn(unary, op) && expr.length === 2 && Array.isArray(a))
      return unary[op](a);
    if (expr.length !== 3) invalid();
    const b = visit(expr[2], depth + 1);
    if (op === "cov" && Array.isArray(a) && Array.isArray(b)) return cov(a, b);
    if (!Object.hasOwn(binary, op)) invalid();
    const fn = binary[op];
    if (!Array.isArray(a) && !Array.isArray(b)) return fn(a, b);
    return x.map((_, i) =>
      fn(Array.isArray(a) ? a[i] : a, Array.isArray(b) ? b[i] : b),
    );
  }
  return Object.fromEntries(
    Object.entries(code).map(([k, v]) => [k, visit(v)]),
  );
}
export function execute(method, x, y, code = programs[method]) {
  const local = programs[method];
  if (
    !code ||
    !Object.hasOwn(programs, method) ||
    JSON.stringify(Object.keys(code).sort()) !==
      JSON.stringify(Object.keys(local).sort())
  )
    invalid();
  function check(a, b) {
    const expected = evaluate(local, a, b);
    if (!Object.values(expected).every(Number.isFinite))
      fail(
        "Undefined result. Check the scale and choose columns with variation.",
      );
    if (code === local) return expected;
    const result = evaluate(code, a, b);
    for (const [key, v] of Object.entries(expected)) {
      if (
        !Number.isFinite(result[key]) ||
        Math.abs(result[key] - v) > 1e-8 * Math.max(1, Math.abs(v))
      )
        fail("Program failed local verification. Try the built-in method.");
    }
    return result;
  }
  if (code !== local) {
    check([2, 3, 3, 8, 12], [6, 7, 2, 9, 3]);
    check([-4, 0, 5, 2], [14, 10, 9, 9]);
  }
  return check(x, y);
}

export function parse(text) {
  text = text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  if (text.includes("\0")) fail("Choose a UTF-8 CSV or TSV file.");
  const sep = text.split("\n", 1)[0].includes("\t") ? "\t" : ",";
  const rows = [];
  let row = [],
    field = "",
    quoted = false,
    closed = false;
  for (let i = 0; i <= text.length; i++) {
    const c = text[i] ?? "\n";
    if (quoted) {
      if (c !== '"') field += c;
      else if (text[i + 1] === '"') {
        field += '"';
        i++;
      } else {
        quoted = false;
        closed = true;
      }
    } else if (c === sep || c === "\n") {
      row.push(field.trim());
      field = "";
      closed = false;
      if (row.length > 150) fail("Use at most 150 columns.");
      if (c === "\n") {
        if (row.some(Boolean) || row.length > 1) rows.push(row);
        row = [];
        if (rows.length > 50001 || rows.length * rows[0]?.length > 1000000)
          fail("Use at most 50,000 rows and one million cells.");
      }
    } else if (!field && !closed && c === '"') quoted = true;
    else if (closed || c === '"')
      fail("Check the quotation marks in your file.");
    else field += c;
  }
  if (quoted || rows.length < 3)
    fail("Include a header and at least two rows. Check quoted fields.");
  const headers = rows.shift();
  if (
    headers.some((h) => !h || h.length > 120) ||
    new Set(headers.map((h) => h.toLowerCase())).size !== headers.length
  )
    fail("Use unique, nonempty column names up to 120 characters.");
  if (rows.some((r) => r.length !== headers.length))
    fail("Every row must match the header width.");
  const columns = headers
    .map((name, i) => {
      const values = rows.map((r) =>
        /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(r[i])
          ? Number(r[i])
          : NaN,
      );
      return { name, values, count: values.filter(Number.isFinite).length };
    })
    .filter((c) => c.count >= 2);
  if (!columns.length)
    fail("Each analysis needs a column with at least two numbers.");
  return { headers, rows, columns };
}
export function paired(data, plan) {
  const a = data.columns[plan.x],
    b = data.columns[plan.y];
  const single = plan.method === "summary";
  if (!a || (!single && (!b || a === b)))
    fail("Select two different numeric columns.");
  const x = [],
    y = [];
  a.values.forEach((v, i) => {
    if (Number.isFinite(v) && (single || Number.isFinite(b.values[i]))) {
      x.push(v);
      if (!single) y.push(b.values[i]);
    }
  });
  if (x.length < 2)
    fail("Fewer than two complete rows. Check missing or nonnumeric cells.");
  return { x, y: single ? null : y, excluded: data.rows.length - x.length };
}

// Parse common requests locally. Ambiguous prompts go to the analysis builder.
export function interpret(text, cols, previous) {
  const q = text.toLowerCase();
  const method = /spearman|rank correlation/.test(q)
    ? "spearman"
    : /regress|predict|slope|linear fit/.test(q)
      ? "regression"
      : /paired|change|difference|before and after/.test(q)
        ? "change"
        : /summar|mean|median|average|distribution|describe|standard deviation/.test(
              q,
            )
          ? "summary"
          : /correlat|relationship|relate|association|pearson|track/.test(q)
            ? "pearson"
            : null;
  if (!method) return null;
  const found = cols
    .map(({ name }, i) => {
      const short = name
        .toLowerCase()
        .replace(/\s*[([][^)\]]*[)\]]$/, "")
        .trim();
      const phrase = (
        q.includes(name.toLowerCase()) ? name.toLowerCase() : short
      ).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      return {
        i,
        pos: phrase
          ? q.search(
              new RegExp(
                "(?<![\\p{L}\\p{N}_])" + phrase + "(?![\\p{L}\\p{N}_])",
                "u",
              ),
            )
          : -1,
      };
    })
    .filter((v) => v.pos >= 0)
    .sort((a, b) => a.pos - b.pos);
  if (
    !found.length &&
    /^(?:(?:try|use|now|run) )?(?:spearman|pearson|linear regression|paired change)(?: correlation)?[.?!]?$/i.test(
      q.trim(),
    ) &&
    previous &&
    method !== "summary" &&
    previous.method !== "summary"
  )
    return { ...previous, method };
  if (found.length !== (method === "summary" ? 1 : 2)) return null;
  let x = found[0].i,
    y = found[1]?.i;
  if (
    method === "regression" &&
    /\b(from|on|using)\b/.test(q.slice(found[0].pos, found[1].pos))
  )
    [x, y] = [y, x];
  return { method, x, y };
}

// Exact two-sided null tail for independent bivariate normal pairs:
// I_(1-r²)((n-2)/2, 1/2). The beta normaliser uses half-integer recurrence.
export function pearsonP(r, n) {
  if (n < 3) return null;
  if (Math.abs(r) >= 1) return 0;
  if (r === 0) return 1;
  const a = (n - 2) / 2,
    b = 0.5;
  let norm = n % 2 ? Math.PI : 2;
  for (let k = n % 2 ? 0.5 : 1; k < a; k++) norm *= k / (k + 0.5);
  const t = r * r;
  const scale = Math.exp(a * Math.log1p(-t) + b * Math.log(t)) / norm;
  const p =
    1 - t < (a + 1) / (a + b + 2)
      ? (scale * betaFraction(a, b, 1 - t)) / a
      : 1 - (scale * betaFraction(b, a, t)) / b;
  return Math.max(0, Math.min(1, p));
}

// Evaluate the continued fraction on the faster-converging side.
function betaFraction(a, b, x) {
  const safe = (z) => (Math.abs(z) < 1e-280 ? 1e-280 : z);
  let c = 1,
    d = 1 / safe(1 - (x * (a + b)) / (a + 1)),
    value = d;
  function update(v) {
    d = 1 / safe(1 + v * d);
    c = safe(1 + v / c);
    value *= c * d;
    return c * d;
  }
  for (let m = 1; m <= 500; m++) {
    const k = a + 2 * m;
    update((m * (b - m) * x) / ((k - 1) * k));
    const factor = update((-(a + m) * (a + b + m) * x) / (k * (k + 1)));
    if (Math.abs(factor - 1) < 1e-13) return value;
  }
  fail("The p-value did not converge for these inputs.");
}

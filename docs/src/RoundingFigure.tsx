const EDIT = [3, 4, 2, 4, 3, 1, 4, 3];

const plain = EDIT.map((d) => Math.round(d / 10) * 10);

const diffused: number[] = [];
let carry = 0;
for (const d of EDIT) {
  const want = d + carry;
  const got = Math.round(want / 10) * 10;
  diffused.push(got);
  carry = want - got;
}

const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
const fmt = (tenths: number) =>
  tenths === 0 ? "0" : `+${tenths % 10 === 0 ? tenths / 10 : (tenths / 10).toFixed(1)}`;

function Row({
  name,
  values,
  rounded,
}: {
  name: string;
  values: number[];
  rounded?: boolean;
}) {
  const total = sum(values);
  return (
    <tr>
      <th scope="row">{name}</th>
      {values.map((v, i) => (
        <td key={i} className={v === 0 ? "is-zero" : rounded ? "is-kept" : ""}>
          {fmt(v)}
        </td>
      ))}
      <td className={rounded ? (total === 0 ? "is-lost" : "is-kept") : ""}>
        {fmt(total)}
      </td>
    </tr>
  );
}

export default function RoundingFigure() {
  return (
    <figure className="panel">
      <div className="panel-heading">
        Small weight updates under plain rounding vs. error diffusion
      </div>
      <div className="overflow-x-auto">
        <table className="table table-grid min-w-[600px]">
          <thead>
            <tr>
              <th scope="col">Delta (quant steps)</th>
              {EDIT.map((_, i) => (
                <th key={i} scope="col">
                  w<sub>{i + 1}</sub>
                </th>
              ))}
              <th scope="col">Total</th>
            </tr>
          </thead>
          <tbody>
            <Row name="Requested edit" values={EDIT} />
            <Row name="Plain rounding" values={plain} rounded />
            <Row name="Error diffusion" values={diffused} rounded />
          </tbody>
        </table>
      </div>
      <figcaption className="panel-footer">
        Values are in units of one quantization step. Because every individual
        delta is below 0.5 steps, nearest rounding drops the entire edit to
        zero. Carrying the residual error along the row preserves the net
        projection (simplified 1D illustration).
      </figcaption>
    </figure>
  );
}

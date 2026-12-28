// Internal renderer for the V55 pixel comparisons.
const fs = require('node:fs');
const sharp = require('sharp');
const [input, output, ...args] = process.argv.slice(2);
function option(key, fallback) {
  const i = args.indexOf(key);
  return i < 0 ? fallback : args[i + 1];
}
async function render() {
  const scale = Number(option('--scale', 1));
  if (!(scale > 0) || !Number.isFinite(scale)) throw Error('Invalid scale');
  const png = await sharp(fs.readFileSync(input), {density: 72 * scale})
    .flatten({background: option('--background', '#ffffff')})
    .withIccProfile('srgb').png().toBuffer();
  fs.writeFileSync(output, png, {flag: 'wx'});
}
render().catch(error => {console.error(error); process.exitCode = 1;});

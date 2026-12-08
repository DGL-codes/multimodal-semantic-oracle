// Keep proving/setup usable on a workstation. This changes parallelism only.
const os = require("os");
const requested = Number(process.env.TRUTHFINDER_SNARK_THREADS || 4);
const threads = Math.floor(Math.max(1, Math.min(32, Number.isFinite(requested) ? requested : 4)));
const cpus = os.cpus();
os.cpus = () => cpus.slice(0, threads);
Object.defineProperty(globalThis, "navigator", {
    value: { hardwareConcurrency: threads },
    configurable: true
});

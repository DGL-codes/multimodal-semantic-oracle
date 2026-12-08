// Circom 0.5's wasm emitter spreads entire bytecode arrays into push().
// Large circuits exceed V8's argument limit. Patch that emitter in memory,
// preserving the installed package and the generated constraints/bytecode.
const fs = require("fs");
const Module = require("module");
const path = require("path");
const FunctionBuilder = require("wasmbuilder/src/functionbuilder.js");

FunctionBuilder.prototype.addCode = function (...blocks) {
    for (const block of blocks) {
        if (Array.isArray(block)) {
            for (const byte of block) this.code.push(byte);
        } else {
            this.code.push(block);
        }
    }
};

const filename = require.resolve("circom/ports/wasm/builder.js");
const source = fs.readFileSync(filename, "utf8").replace(
    "res.push(...flatArray(c[i]));",
    "for (const byte of flatArray(c[i])) res.push(byte);"
);
const emitter = new Module(filename, module);
emitter.filename = filename;
emitter.paths = Module._nodeModulePaths(path.dirname(filename));
emitter._compile(source, filename);
require.cache[filename] = emitter;
require("circom/cli.js");

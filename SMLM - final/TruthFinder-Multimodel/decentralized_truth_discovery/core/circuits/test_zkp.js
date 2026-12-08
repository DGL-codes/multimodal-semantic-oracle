// Run the actual Python circuit/witness/prove/verify tests from the existing file.
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const root = path.resolve(__dirname, '../../..');
const localPython = path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const python = process.env.TRUTHFINDER_PYTHON_BIN || (fs.existsSync(localPython) ? localPython : 'python');
const result = spawnSync(python, ['-B', '-m', 'unittest', '-v',
    'test_semantic_truth_paper_alignment.TestSemanticProofRules',
    'test_semantic_truth_paper_alignment.TestSemanticProofExports',
    'test_semantic_truth_paper_alignment.TestSemanticProofGroth16'], {
    cwd: root,
    stdio: 'inherit',
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' }
});
if (result.error) console.error(result.error.message);
process.exit(result.status === null ? 1 : result.status);

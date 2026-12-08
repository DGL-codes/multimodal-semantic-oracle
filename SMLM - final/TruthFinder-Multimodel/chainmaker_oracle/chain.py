"""The ChainMaker CMC transport for the standalone oracle contract."""

import base64
import binascii
from dataclasses import dataclass
import json
import re
import subprocess


TOKEN = re.compile(r"[A-Za-z0-9_-]{1,64}")
BATCH_INDEX = re.compile(r"0|[1-9][0-9]{0,17}")
MODALITIES = ("image", "audio", "video")
HASH = re.compile(r"[0-9a-f]{64}")


class ChainError(RuntimeError):
    pass


@dataclass(frozen=True)
class Request:
    request_id: int
    dataset_id: str
    batch_index: int
    modality: str
    status: str
    result_uri: str = ""
    result_sha256: str = ""
    failure: str = ""


def validate_query(dataset_id, batch_index, modality):
    if not isinstance(dataset_id, str) or not TOKEN.fullmatch(dataset_id):
        raise ValueError("Dataset ID must be 1 to 64 ASCII letters, digits, hyphens or underscores.")
    if not BATCH_INDEX.fullmatch(str(batch_index)):
        raise ValueError("Batch index must be a nonnegative decimal integer of at most 18 digits.")
    if modality not in MODALITIES:
        raise ValueError(f"Unsupported modality: {modality}")


def parse_record(record):
    if record == "missing":
        return None
    fields = record.split("|")
    if len(fields) != 8:
        raise ChainError("Expected an eight-field oracle request record.")
    status, request_id, dataset, batch, modality, uri, digest, failure = fields
    validate_query(dataset, batch, modality)
    if not BATCH_INDEX.fullmatch(request_id) or int(request_id) < 1:
        raise ChainError("Invalid request ID returned by the contract.")
    valid = (
        status == "pending" and not (uri or digest or failure)
        or status == "completed" and uri and HASH.fullmatch(digest) and not failure
        or status == "failed" and TOKEN.fullmatch(failure) and not (uri or digest)
    )
    if not valid:
        raise ChainError("Malformed oracle request state.")
    return Request(int(request_id), dataset, int(batch), modality, status, uri, digest, failure)


def decode_result(value):
    """Accept CMC's plain text and protobuf JSON byte encodings."""
    if isinstance(value, str):
        # CMC 2.3.7 formats ABI-decoded return values as a Go slice, e.g. [missing].
        if value.startswith("[") and value.endswith("]"):
            value = value[1:-1]
        if value == "missing" or "|" in value:
            return value
    try:
        if isinstance(value, list):
            raw = bytes(value)
        elif re.fullmatch(r"(?:0x)?(?:[0-9a-fA-F]{2})+", value):
            raw = bytes.fromhex(value.removeprefix("0x"))
        else:
            raw = base64.b64decode(value, validate=True)
        if len(raw) >= 64 and int.from_bytes(raw[:32], "big") == 32:
            length = int.from_bytes(raw[32:64], "big")
            if len(raw) != 64 + ((length + 31) // 32) * 32:
                raise ChainError("Invalid Solidity string length.")
            raw = raw[64:64 + length]
        return raw.decode("ascii")
    except (binascii.Error, TypeError, UnicodeDecodeError, ValueError) as exc:
        raise ChainError("Unable to decode the CMC contract result.") from exc


def read_response(stdout):
    """Parse the last CMC JSON response even if the SDK prints log lines."""
    decoder = json.JSONDecoder()
    response = None
    offset = 0
    while (offset := stdout.find("{", offset)) >= 0:
        try:
            candidate, end = decoder.raw_decode(stdout, offset)
        except json.JSONDecodeError:
            offset += 1
            continue
        if isinstance(candidate, dict) and any(
            key in candidate for key in ("code", "contract_result", "contractResult", "result")
        ):
            response = candidate
        offset = end
    if response is None:
        raise ChainError("CMC did not return a JSON response. Check the SDK config and CLI version.")
    result = response.get("contract_result", response.get("contractResult", response))
    if response.get("code", 0) not in (0, "0", "SUCCESS"):
        contract_message = result.get("message") if isinstance(result, dict) else None
        detail = contract_message or response.get("message") or response["code"]
        tx_id = response.get("tx_id") or response.get("txId")
        suffix = f" (tx_id={tx_id})" if tx_id else ""
        raise ChainError(f"ChainMaker rejected the transaction: {detail}{suffix}")
    if isinstance(result, dict) and result.get("code", 0) in (0, "0", "SUCCESS"):
        if result.get("result") is not None:
            return decode_result(result["result"])
    detail = result.get("message", "no contract result") if isinstance(result, dict) else result
    raise ChainError(f"Contract call failed: {detail}")


class Cmc:
    def __init__(self, config):
        self.command = config["command"]
        if not isinstance(self.command, list) or not self.command or not all(
            isinstance(part, str) and part for part in self.command
        ):
            raise ValueError("chain.command must contain the CMC executable and optional arguments.")
        self.sdk_config = config["sdk_config"]
        self.abi_file = config["abi_file"]
        self.contract_name = config["contract_name"]
        self.timeout = config.get("timeout_seconds", 90)

    def call(self, method, *arguments, write=False):
        # CMC packs EVM arguments by ABI type and position. Every input used by
        # this contract's CMC entry points has Solidity type string.
        params = [{"string": str(argument)} for argument in arguments]
        command = [
            *self.command, "client", "contract", "user", "invoke" if write else "get",
            f"--contract-name={self.contract_name}", f"--method={method}",
            f"--sdk-conf-path={self.sdk_config}", f"--abi-file-path={self.abi_file}",
            "--params=" + json.dumps(params, separators=(",", ":")),
        ]
        if write:
            command.append("--sync-result=true")
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=self.timeout, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ChainError(f"CMC {method}: {exc}") from exc
        if result.returncode:
            detail = (result.stderr.strip() or result.stdout.strip())[-1800:]
            raise ChainError(f"CMC {method} exited with {result.returncode}: {detail}")
        return read_response(result.stdout)

    def submit(self, dataset_id, batch_index, modality):
        validate_query(dataset_id, batch_index, modality)
        response = self.call("requestOracle", dataset_id, batch_index, modality, write=True)
        match = re.fullmatch(r"submitted\|([1-9][0-9]{0,17})", response)
        if not match:
            raise ChainError("Request transaction did not return a request ID.")
        return int(match[1])

    def get(self, request_id):
        return parse_record(self.call("getRequest", request_id))

    def next_request(self):
        request = parse_record(self.call("nextRequest"))
        if request is not None and request.status != "pending":
            raise ChainError("Expected the contract cursor to identify a pending request.")
        return request

    def complete(self, request_id, uri, digest):
        return parse_record(self.call("completeRequest", request_id, uri, digest, write=True))

    def fail(self, request_id, reason):
        return parse_record(self.call("failRequest", request_id, reason, write=True))

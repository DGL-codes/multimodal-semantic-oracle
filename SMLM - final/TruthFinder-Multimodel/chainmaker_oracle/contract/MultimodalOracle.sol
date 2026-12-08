// SPDX-License-Identifier: MIT
pragma solidity 0.8.20;

contract MultimodalOracle {
    enum Status { Missing, Pending, Completed, Failed }

    struct Request {
        string datasetId;
        string batchIndex;
        string modality;
        Status status;
        string resultUri;
        string resultSha256;
        string failure;
    }

    address public immutable reporter;
    uint256 private newestRequest;
    uint256 private nextPendingId = 1;
    mapping(uint256 => Request) private requests;

    event OracleRequested(uint256 indexed requestId, string datasetId, string batchIndex, string modality);
    event OracleCompleted(uint256 indexed requestId, string resultUri, string resultSha256);
    event OracleFailed(uint256 indexed requestId, string reason);

    constructor() {
        reporter = msg.sender;
    }

    function requestOracle(string calldata datasetId, string calldata batchIndex, string calldata modality)
        external returns (string memory)
    {
        require(isToken(datasetId, 64), "invalid dataset");
        require(isDecimal(batchIndex), "invalid batch index");
        bytes32 channel = keccak256(bytes(modality));
        require(
            channel == keccak256("image") || channel == keccak256("audio") || channel == keccak256("video"),
            "invalid modality"
        );
        uint256 requestId = ++newestRequest;
        Request storage request = requests[requestId];
        request.datasetId = datasetId;
        request.batchIndex = batchIndex;
        request.modality = modality;
        request.status = Status.Pending;
        emit OracleRequested(requestId, datasetId, batchIndex, modality);
        return string.concat("submitted|", decimal(requestId));
    }

    // The service resumes from this on-chain cursor after a restart.
    function nextRequest() external view returns (string memory) {
        return requestRecord(nextPendingId);
    }

    function getRequest(string calldata requestId) external view returns (string memory) {
        return requestRecord(parseId(requestId));
    }

    function completeRequest(string calldata requestId, string calldata resultUri, string calldata resultSha256)
        external returns (string memory)
    {
        uint256 id = parseId(requestId);
        checkReporter(id);
        bytes memory uri = bytes(resultUri);
        require(uri.length > 0 && uri.length <= 512, "invalid result URI");
        for (uint256 i; i < uri.length; ++i) {
            require(uri[i] >= 0x21 && uri[i] <= 0x7e && uri[i] != 0x7c, "invalid URI character");
        }
        bytes memory digest = bytes(resultSha256);
        require(digest.length == 64, "invalid SHA-256 length");
        for (uint256 i; i < digest.length; ++i) {
            require(
                (digest[i] >= 0x30 && digest[i] <= 0x39) || (digest[i] >= 0x61 && digest[i] <= 0x66),
                "invalid SHA-256 character"
            );
        }
        Request storage request = requests[id];
        request.status = Status.Completed;
        request.resultUri = resultUri;
        request.resultSha256 = resultSha256;
        ++nextPendingId;
        emit OracleCompleted(id, resultUri, resultSha256);
        return requestRecord(id);
    }

    function failRequest(string calldata requestId, string calldata reason) external returns (string memory) {
        uint256 id = parseId(requestId);
        checkReporter(id);
        require(isToken(reason, 64), "invalid reason");
        Request storage request = requests[id];
        request.status = Status.Failed;
        request.failure = reason;
        ++nextPendingId;
        emit OracleFailed(id, reason);
        return requestRecord(id);
    }

    function checkReporter(uint256 id) private view {
        require(msg.sender == reporter, "reporter only");
        require(id == nextPendingId && requests[id].status == Status.Pending, "request not pending");
    }

    function requestRecord(uint256 id) private view returns (string memory) {
        Request storage request = requests[id];
        if (request.status == Status.Missing) return "missing";
        string memory status = "pending";
        if (request.status == Status.Completed) status = "completed";
        if (request.status == Status.Failed) status = "failed";
        return string.concat(
            status, "|", decimal(id), "|", request.datasetId, "|", request.batchIndex, "|",
            request.modality, "|", request.resultUri, "|", request.resultSha256, "|", request.failure
        );
    }

    function isToken(string calldata value, uint256 maxLength) private pure returns (bool) {
        bytes calldata data = bytes(value);
        if (data.length == 0 || data.length > maxLength) return false;
        for (uint256 i; i < data.length; ++i) {
            bytes1 c = data[i];
            if (!((c >= 0x30 && c <= 0x39) || (c >= 0x41 && c <= 0x5a)
                || (c >= 0x61 && c <= 0x7a) || c == 0x2d || c == 0x5f)) return false;
        }
        return true;
    }

    function isDecimal(string calldata value) private pure returns (bool) {
        bytes calldata data = bytes(value);
        if (data.length == 0 || data.length > 18 || (data.length > 1 && data[0] == 0x30)) return false;
        for (uint256 i; i < data.length; ++i) {
            if (data[i] < 0x30 || data[i] > 0x39) return false;
        }
        return true;
    }

    function parseId(string calldata value) private pure returns (uint256 id) {
        require(isDecimal(value), "invalid request ID");
        bytes calldata data = bytes(value);
        for (uint256 i; i < data.length; ++i) id = id * 10 + (uint8(data[i]) - 48);
        require(id > 0, "invalid request ID");
    }

    function decimal(uint256 value) private pure returns (string memory) {
        if (value == 0) return "0";
        uint256 remaining = value;
        uint256 length;
        while (remaining != 0) {
            ++length;
            remaining /= 10;
        }
        bytes memory digits = new bytes(length);
        while (value != 0) {
            digits[--length] = bytes1(uint8(48 + value % 10));
            value /= 10;
        }
        return string(digits);
    }
}

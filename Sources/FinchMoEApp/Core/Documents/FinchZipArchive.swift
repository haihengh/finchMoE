import Compression
import Foundation

/// The small slice of ZIP this app needs: reading the `word/document.xml`
/// part of a `.docx`, and writing the OOXML package the exporter produces.
///
/// DOCX parts are typically DEFLATE-compressed, so both method 8 and stored
/// entries are read. The writer always stores entries uncompressed — a
/// generated answer is a few kilobytes, and stored entries keep the writer
/// free of an encoder and make the XML inspectable in a hex dump.
public enum FinchZipArchive {
    public enum Error: Swift.Error, LocalizedError, Equatable {
        case notAZip
        case zip64Unsupported
        case corrupt(String)
        case unsupportedCompression(UInt16)
        case entryTooLarge
        case compressionFailed

        public var errorDescription: String? {
            switch self {
            case .notAZip:
                "The file is not a valid Office document."
            case .zip64Unsupported:
                "ZIP64 Office documents are not supported."
            case .corrupt(let reason):
                "The Office document is damaged: \(reason)."
            case .unsupportedCompression(let method):
                "The Office document uses unsupported compression (\(method))."
            case .entryTooLarge:
                "The Office document contains an oversized part."
            case .compressionFailed:
                "The Office document's text could not be decompressed."
            }
        }
    }

    /// Reads every file entry into memory. Directories are skipped.
    public static func read(_ archive: Data) throws -> [String: Data] {
        let length = archive.count
        guard length >= 22 else { throw Error.notAZip }

        // The end-of-central-directory record is at the tail; the comment
        // after it is at most 65,535 bytes.
        let earliest = max(0, length - 22 - 65_535)
        var eocd = -1
        var offset = length - 22
        while offset >= earliest {
            if u32(archive, offset) == 0x0605_4B50 {
                eocd = offset
                break
            }
            offset -= 1
        }
        guard eocd >= 0 else { throw Error.notAZip }

        let entryCount = Int(u16(archive, eocd + 10) ?? 0)
        let centralOffset = Int(u32(archive, eocd + 16) ?? 0)
        if entryCount == 0xFFFF || centralOffset == 0xFFFF_FFFF {
            throw Error.zip64Unsupported
        }
        guard entryCount < 100_000,
              centralOffset >= 0, centralOffset < length else {
            throw Error.corrupt("bad central directory")
        }

        var entries: [String: Data] = [:]
        var pointer = centralOffset
        for _ in 0..<entryCount {
            guard u32(archive, pointer) == 0x0201_4B50 else {
                throw Error.corrupt("bad central entry")
            }
            let method = u16(archive, pointer + 10) ?? 0xFFFF
            let crc = u32(archive, pointer + 16) ?? 0
            let compressedSize = Int(u32(archive, pointer + 20) ?? 0)
            let uncompressedSize = Int(u32(archive, pointer + 24) ?? 0)
            let nameLength = Int(u16(archive, pointer + 28) ?? 0)
            let extraLength = Int(u16(archive, pointer + 30) ?? 0)
            let commentLength = Int(u16(archive, pointer + 32) ?? 0)
            let localOffset = Int(u32(archive, pointer + 42) ?? 0)
            let nameStart = pointer + 46
            let nameEnd = nameStart + nameLength
            guard nameEnd <= length else { throw Error.corrupt("bad name") }
            let nameData = archive.subdata(in: nameStart..<nameEnd)
            let name = String(data: nameData, encoding: .utf8)
                ?? String(data: nameData, encoding: .isoLatin1)
                ?? ""
            pointer = nameEnd + extraLength + commentLength

            guard !name.hasSuffix("/"), !name.isEmpty else { continue }
            guard uncompressedSize <= 512 * 1024 * 1024 else {
                throw Error.entryTooLarge
            }

            guard u32(archive, localOffset) == 0x0403_4B50 else {
                throw Error.corrupt("bad local entry")
            }
            let localNameLength = Int(u16(archive, localOffset + 26) ?? 0)
            let localExtraLength = Int(u16(archive, localOffset + 28) ?? 0)
            let dataStart = localOffset + 30 + localNameLength + localExtraLength
            let dataEnd = dataStart + compressedSize
            guard dataStart >= 0, dataEnd <= length else {
                throw Error.corrupt("bad entry data")
            }
            let payload = archive.subdata(in: dataStart..<dataEnd)

            let data: Data
            switch method {
            case 0:
                data = payload
            case 8:
                data = try inflate(payload, size: uncompressedSize)
            default:
                throw Error.unsupportedCompression(method)
            }
            guard data.count == uncompressedSize else {
                throw Error.corrupt("size mismatch for \(name)")
            }
            if crc != 0, crc32(data) != crc {
                throw Error.corrupt("checksum mismatch for \(name)")
            }
            entries[name] = data
        }
        return entries
    }

    /// Writes a flat archive with stored (uncompressed) entries in order.
    public static func write(_ entries: [(name: String, data: Data)]) -> Data {
        var output = Data()
        output.reserveCapacity(
            entries.reduce(0) { $0 + $1.data.count + $1.name.utf8.count + 76 })

        struct Central {
            let name: Data
            let crc: UInt32
            let size: UInt32
            let offset: UInt32
        }
        var central: [Central] = []
        central.reserveCapacity(entries.count)

        for entry in entries {
            let name = Data(entry.name.utf8)
            let crc = crc32(entry.data)
            guard let size = UInt32(exactly: entry.data.count),
                  let offset = UInt32(exactly: output.count) else {
                preconditionFailure("generated document is too large for ZIP32")
            }
            appendU32(&output, 0x0403_4B50)      // local file header
            appendU16(&output, 20)               // version needed
            appendU16(&output, 0x0800)           // UTF-8 names
            appendU16(&output, 0)                // method: stored
            appendU16(&output, 0)                // time
            appendU16(&output, 0x0021)           // date: 1980-01-01
            appendU32(&output, crc)
            appendU32(&output, size)             // compressed size
            appendU32(&output, size)             // uncompressed size
            appendU16(&output, UInt16(name.count))
            appendU16(&output, 0)                // extra length
            output.append(name)
            output.append(entry.data)
            central.append(Central(name: name, crc: crc,
                                   size: size, offset: offset))
        }

        let centralOffset = UInt32(output.count)
        for entry in central {
            appendU32(&output, 0x0201_4B50)      // central directory header
            appendU16(&output, 20)               // version made by
            appendU16(&output, 20)               // version needed
            appendU16(&output, 0x0800)           // UTF-8 names
            appendU16(&output, 0)                // method: stored
            appendU16(&output, 0)                // time
            appendU16(&output, 0x0021)           // date
            appendU32(&output, entry.crc)
            appendU32(&output, entry.size)
            appendU32(&output, entry.size)
            appendU16(&output, UInt16(entry.name.count))
            appendU16(&output, 0)                // extra length
            appendU16(&output, 0)                // comment length
            appendU16(&output, 0)                // disk number
            appendU16(&output, 0)                // internal attributes
            appendU32(&output, 0)                // external attributes
            appendU32(&output, entry.offset)
            output.append(entry.name)
        }
        let centralSize = UInt32(output.count) - centralOffset

        appendU32(&output, 0x0605_4B50)          // end of central directory
        appendU16(&output, 0)                    // disk number
        appendU16(&output, 0)                    // central directory disk
        appendU16(&output, UInt16(central.count))
        appendU16(&output, UInt16(central.count))
        appendU32(&output, centralSize)
        appendU32(&output, centralOffset)
        appendU16(&output, 0)                    // comment length
        return output
    }

    // MARK: - DEFLATE

    private static func inflate(_ payload: Data, size: Int) throws -> Data {
        guard size > 0 else { return Data() }
        var destination = Data(count: size)
        let written = destination.withUnsafeMutableBytes { destinationBytes -> Int in
            payload.withUnsafeBytes { sourceBytes -> Int in
                guard let destinationBase = destinationBytes
                        .bindMemory(to: UInt8.self).baseAddress,
                      let sourceBase = sourceBytes
                        .bindMemory(to: UInt8.self).baseAddress else {
                    return 0
                }
                return compression_decode_buffer(
                    destinationBase, size,
                    sourceBase, payload.count,
                    nil, COMPRESSION_ZLIB)
            }
        }
        guard written == size else { throw Error.compressionFailed }
        return destination
    }

    // MARK: - Little-endian helpers

    private static func u16(_ data: Data, _ offset: Int) -> UInt16? {
        guard offset >= 0, offset + 2 <= data.count else { return nil }
        return UInt16(data[offset]) | UInt16(data[offset + 1]) << 8
    }

    private static func u32(_ data: Data, _ offset: Int) -> UInt32? {
        guard offset >= 0, offset + 4 <= data.count else { return nil }
        return UInt32(data[offset])
            | UInt32(data[offset + 1]) << 8
            | UInt32(data[offset + 2]) << 16
            | UInt32(data[offset + 3]) << 24
    }

    private static func appendU16(_ data: inout Data, _ value: UInt16) {
        data.append(UInt8(value & 0xFF))
        data.append(UInt8(value >> 8))
    }

    private static func appendU32(_ data: inout Data, _ value: UInt32) {
        data.append(UInt8(value & 0xFF))
        data.append(UInt8((value >> 8) & 0xFF))
        data.append(UInt8((value >> 16) & 0xFF))
        data.append(UInt8((value >> 24) & 0xFF))
    }

    // MARK: - CRC-32

    private static let crcTable: [UInt32] = (0..<256).map { index -> UInt32 in
        var value = UInt32(index)
        for _ in 0..<8 {
            value = value & 1 == 1
                ? 0xEDB8_8320 ^ (value >> 1)
                : value >> 1
        }
        return value
    }

    static func crc32(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xFFFF_FFFF
        for byte in data {
            crc = crcTable[Int((crc ^ UInt32(byte)) & 0xFF)] ^ (crc >> 8)
        }
        return crc ^ 0xFFFF_FFFF
    }
}

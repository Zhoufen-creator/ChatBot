import os
import shutil
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from app.readers.markitdown_reader import clean_markdown, convert_to_markdown

OLE_SIGNATURE = bytes.fromhex("D0 CF 11 E0 A1 B1 1A E1")
MAX_EXPANDED_DOCX_BYTES = 25 * 1024 * 1024
MAX_CONVERTED_BYTES = 5 * 1024 * 1024


def validate_docx(content: bytes) -> None:
    """DOCX là ZIP: chặn ZIP bomb, tệp mã hóa mật khẩu và tệp không phải Word trước khi chuyển đổi."""
    try:
        with ZipFile(BytesIO(content)) as package:
            parts = package.infolist()
            if len(parts) > 1000 or sum(part.file_size for part in parts) > MAX_EXPANDED_DOCX_BYTES:
                raise ValueError("Nội dung DOCX sau giải nén vượt quá giới hạn.")
            if "word/document.xml" not in package.namelist() or any(part.flag_bits & 1 for part in parts):
                raise ValueError("DOCX không hợp lệ hoặc có mật khẩu.")
    except BadZipFile as error:
        raise ValueError("Không đọc được DOCX. Hãy kiểm tra lại file.") from error


def read_word_markdown(content: bytes, extension: str) -> str:
    """Đọc .docx (hoặc .doc đã chuyển qua LibreOffice) thành Markdown bằng MarkItDown."""
    docx = content if extension == ".docx" else _convert_legacy_doc_to_docx(content)
    validate_docx(docx)
    return clean_markdown(convert_to_markdown(docx, ".docx"))


def find_libreoffice() -> Path | None:
    configured = os.environ.get("LIBREOFFICE_PATH")
    if configured:
        path = Path(configured)
        return path.resolve() if path.is_file() else None

    for command in ("soffice.com", "soffice.exe", "soffice"):
        executable = shutil.which(command)
        if executable:
            return Path(executable).resolve()
    for variable in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
        directory = os.environ.get(variable)
        if directory:
            path = Path(directory) / "LibreOffice" / "program" / "soffice.com"
            if path.is_file():
                return path
    return None


def _convert_legacy_doc_to_docx(content: bytes) -> bytes:
    if not content.startswith(OLE_SIGNATURE):
        raise ValueError("File .doc không đúng định dạng Word cũ.")
    executable = find_libreoffice()
    if executable is None:
        raise ValueError("Để đọc .doc, hãy cài LibreOffice hoặc mở file và lưu lại dưới dạng .docx.")

    with TemporaryDirectory(prefix="chatbox-doc-") as directory:
        folder = Path(directory).resolve()
        source = folder / "document.doc"
        source.write_bytes(content)
        profile = folder / "profile"
        (profile / "user").mkdir(parents=True)
        # Hồ sơ riêng tránh ảnh hưởng phiên LibreOffice của người dùng và tắt macro từ file tải lên.
        (profile / "user" / "registrymodifications.xcu").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<oor:items xmlns:oor="http://openoffice.org/2001/registry">'
            '<item oor:path="/org.openoffice.Office.Common/Security/Scripting">'
            '<prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop>'
            "</item></oor:items>",
            encoding="utf-8",
        )
        arguments = [
            str(executable),
            f"-env:UserInstallation={profile.as_uri()}",
            "--headless",
            "--convert-to",
            "docx:Office Open XML Text",
            "--outdir",
            str(folder),
            str(source),
        ]
        try:
            subprocess.run(
                arguments,
                capture_output=True,
                check=True,
                timeout=60,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError("LibreOffice không chuyển được .doc. Hãy kiểm tra file hoặc lưu lại thành .docx.") from error

        converted = folder / "document.docx"
        if not converted.is_file() or converted.stat().st_size > MAX_CONVERTED_BYTES:
            raise ValueError("LibreOffice không tạo được DOCX hợp lệ từ file .doc.")
        return converted.read_bytes()

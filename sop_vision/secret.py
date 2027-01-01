"""用 Windows 內建的資料保護（DPAPI）加密密碼：只有這台電腦上的同一個 Windows 帳號能解開。"""

from __future__ import annotations

import base64
import ctypes
import sys

NO_WINDOW = 1  # CRYPTPROTECT_UI_FORBIDDEN：無人操作時不要跳出視窗


class SecretError(RuntimeError):
    pass


class _Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.POINTER(ctypes.c_char))]


def protect(text: str) -> str:
    return base64.b64encode(_convert("CryptProtectData", text.encode())).decode()


def unprotect(secret: str) -> str:
    return _convert("CryptUnprotectData", base64.b64decode(secret)).decode()


def _convert(function: str, content: bytes) -> bytes:
    if sys.platform != "win32":
        raise SecretError("保存密碼只支援 Windows")
    buffer = ctypes.create_string_buffer(content, len(content))
    source, result = _Blob(len(content), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), _Blob()
    convert = getattr(ctypes.WinDLL("crypt32"), function)
    if not convert(ctypes.byref(source), None, None, None, None, NO_WINDOW, ctypes.byref(result)):
        raise SecretError("無法讀取保存的密碼，可能換了 Windows 帳號或電腦，請重新連線 NX")
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        free = ctypes.WinDLL("kernel32").LocalFree
        free.argtypes, free.restype = [ctypes.c_void_p], ctypes.c_void_p
        free(result.data)

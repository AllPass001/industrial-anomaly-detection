"""Read Windows camera names in OpenCV Media Foundation index order."""

import ctypes as ct
from dataclasses import dataclass
import logging
import sys
from uuid import UUID

GUID = ct.c_ubyte * 16


def _guid(value):
    return GUID.from_buffer_copy(UUID(value).bytes_le)


_SOURCE_TYPE = _guid("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")
_VIDEO_CAPTURE = _guid("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")
_FRIENDLY_NAME = _guid("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")
_DEVICE_LINK = _guid("58f0aad8-22bf-4f8a-bb3d-d2c4978c6e2f")

# The connected SARGO action camera identifies itself by this USB hardware ID
# in PC Camera mode, and Windows calls it "UVC Camera".
_SARGO_USB = "vid_1f3a&pid_100e"


@dataclass(frozen=True)
class VideoDevice:
    index: int
    name: str
    link: str

    @property
    def is_sargo(self):
        return _SARGO_USB in self.link.casefold()

    @property
    def label(self):
        return "山狗运动相机" if self.is_sargo else self.name


def _method(interface, slot, result, *arguments):
    vtable = ct.cast(interface, ct.POINTER(ct.POINTER(ct.c_void_p)))[0]
    return ct.WINFUNCTYPE(result, ct.c_void_p, *arguments)(vtable[slot])


def _check(result):
    if result < 0:
        raise OSError(f"Media Foundation HRESULT 0x{result & 0xffffffff:08x}")


def _release(interface):
    # IUnknown.Release is the third COM method.
    _method(interface, 2, ct.c_ulong)(interface)


def _get_string(interface, key, free):
    pointer = ct.c_void_p()
    length = ct.c_uint32()
    # IMFAttributes::GetAllocatedString follows GetString in the SDK vtable.
    read = _method(interface, 13, ct.c_long, ct.POINTER(GUID),
                   ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_uint32))
    result = read(interface, ct.byref(key), ct.byref(pointer), ct.byref(length))
    try:
        return ct.wstring_at(pointer, length.value) if result >= 0 and pointer else ""
    finally:
        if pointer:
            free(pointer)


def _read_devices():
    ole = ct.WinDLL("ole32")
    platform = ct.WinDLL("mfplat")
    media = ct.WinDLL("mf")
    ole.CoInitializeEx.argtypes = (ct.c_void_p, ct.c_ulong)
    ole.CoInitializeEx.restype = ct.c_long
    ole.CoUninitialize.restype = None
    free = ole.CoTaskMemFree
    free.argtypes = (ct.c_void_p,)
    free.restype = None
    platform.MFStartup.argtypes = (ct.c_ulong, ct.c_ulong)
    platform.MFStartup.restype = ct.c_long
    platform.MFShutdown.restype = ct.c_long
    platform.MFCreateAttributes.argtypes = (ct.POINTER(ct.c_void_p), ct.c_uint32)
    platform.MFCreateAttributes.restype = ct.c_long
    media.MFEnumDeviceSources.argtypes = (
        ct.c_void_p, ct.POINTER(ct.POINTER(ct.c_void_p)), ct.POINTER(ct.c_uint32),
    )
    media.MFEnumDeviceSources.restype = ct.c_long

    com = ole.CoInitializeEx(None, 0)
    if com != -2147417850:  # An existing COM apartment can be reused.
        _check(com)
    attributes = ct.c_void_p()
    devices = ct.POINTER(ct.c_void_p)()
    count = ct.c_uint32()
    started = False
    try:
        _check(platform.MFStartup(0x00020070, 0))
        started = True
        _check(platform.MFCreateAttributes(ct.byref(attributes), 1))
        # IMFAttributes::SetGUID is the 25th entry, including IUnknown.
        set_guid = _method(attributes, 24, ct.c_long, ct.POINTER(GUID), ct.POINTER(GUID))
        _check(set_guid(attributes, ct.byref(_SOURCE_TYPE), ct.byref(_VIDEO_CAPTURE)))
        _check(media.MFEnumDeviceSources(attributes, ct.byref(devices), ct.byref(count)))
        return [
            VideoDevice(
                index,
                _get_string(devices[index], _FRIENDLY_NAME, free) or f"设备 {index}",
                _get_string(devices[index], _DEVICE_LINK, free),
            )
            for index in range(count.value)
            if devices[index]
        ]
    finally:
        if devices:
            for index in range(count.value):
                if devices[index]:
                    _release(devices[index])
            free(devices)
        if attributes:
            _release(attributes)
        if started:
            platform.MFShutdown()
        if com >= 0:
            ole.CoUninitialize()


def video_devices():
    if sys.platform == "win32":
        try:
            return _read_devices()
        except OSError:
            logging.debug("Could not list cameras by name", exc_info=True)
    return []

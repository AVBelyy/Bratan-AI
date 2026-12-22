import inspect
from types import SimpleNamespace

from bratan_ai.assistant import HomeTools
from bratan_ai.store import Store
from bratan_ai.tools import REGISTRY, TOOLS, WRITE_TOOLS


def test_every_registered_tool_has_a_method_that_runs_it():
    for name in REGISTRY:
        assert inspect.iscoroutinefunction(getattr(HomeTools, name, None)), name


def test_a_turn_with_every_capability_is_offered_every_tool(tmp_path):
    home = SimpleNamespace(setup_mcp=object(), analysis_statistics=object(),
                           analysis_segments=object())
    tools = HomeTools(home, Store(tmp_path), "user", knowledge=SimpleNamespace(
        enabled=lambda name: True), journal=object(), reminders=object(), admin_setup=True)
    tools.search = object()
    tools.maps = object()
    tools.store.replace_maps_key("fixture-google-maps-key-not-real")
    tools.store.save_settings(maps_llm_verified=1)
    assert tools.available() == set(REGISTRY)
    bare = HomeTools(SimpleNamespace(setup_mcp=None, analysis_statistics=None,
                                     analysis_segments=None), Store(tmp_path), "user")
    assert bare.available() == {"find_entities", "read_home", "control_home", "request_camera"}


def test_tools_keep_one_order_and_names():
    assert [tool["name"] for tool in TOOLS] == list(REGISTRY)
    assert WRITE_TOOLS == {
        "update_device_setup", "update_room_setup", "control_home", "request_camera",
        "propose_memory", "create_reminder", "update_reminder",
    }

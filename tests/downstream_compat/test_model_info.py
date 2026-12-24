"""Downstream compatibility tests for tinker_cookbook.model_info.

Validates that model metadata functions and ModelAttributes remain stable.
"""

from dataclasses import fields

from tinker_cookbook.model_info import ModelAttributes, get_model_attributes


class TestModelAttributes:
    def test_fields(self):
        names = {f.name for f in fields(ModelAttributes)}
        expected = {
            "organization",
            "version_str",
            "size_str",
            "is_chat",
            "is_vl",
        }
        assert expected.issubset(names)

    def test_constructable(self):
        attrs = ModelAttributes(
            organization="test-org",
            version_str="1.0",
            size_str="8B",
            is_chat=True,
        )
        assert attrs.organization == "test-org"
        assert attrs.is_vl is False  # default


class TestModelInfoFunctions:
    def test_get_model_attributes_returns_model_attributes(self):
        attrs = get_model_attributes("Qwen/Qwen3-8B")
        assert isinstance(attrs, ModelAttributes)
        assert attrs.organization == "Qwen"


class TestModelInfoSignatures:
    def test_get_model_attributes_signature(self):
        from tests.downstream_compat.sig_helpers import assert_params

        assert_params(get_model_attributes, ["model_name"])

from ulid import ULID


def new_id(prefix: str) -> str:
    """生成带业务前缀的全局唯一 ULID，例如 new_id('doc') -> 'doc_01JFK...'。"""
    return f"{prefix}_{ULID()}"

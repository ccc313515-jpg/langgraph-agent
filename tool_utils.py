"""
工具容错工具集
================
Agent 项目最容易在面试被追问的一点：工具报错了会怎样？

如果工具直接抛异常，LangGraph 的 tools 节点会中断整条执行链，用户看到的是
一坨 traceback。正确做法是：把异常在工具内部消化掉，转成一段"自然语言错误说明"
返回给模型，模型看到说明后可以自己决定换参数重试、换个工具、或者如实告诉用户。

这里提供两个装饰器：
- robust     把任何异常转成字符串返回，保证 Agent 不崩
- with_retry 对可能瞬时失败的操作用指数退避重试
"""

import functools
import logging
import time

logger = logging.getLogger(__name__)


def robust(func):
    """捕获工具内部所有异常，转成给模型看的错误说明。

    用法（注意 @tool 必须放最外层）：
        @tool
        @robust
        def my_tool(x: str) -> str:
            ...
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            # 记录一行日志即可，不要打印整段 traceback——界面上看起来像崩了
            logger.warning("工具 %s 执行失败：%s: %s", func.__name__, type(e).__name__, e)
            return f"工具 {func.__name__} 执行失败：{type(e).__name__}: {e}。请换个参数或换一种方式。"

    return wrapper


def with_retry(retries: int = 2, base_delay: float = 0.5, backoff: float = 2.0):
    """指数退避重试，用于网络请求这类可能瞬时失败的操作。

    第 1 次失败等 base_delay 秒，第 2 次等 base_delay * backoff 秒，以此类推。
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            delay = base_delay
            last_error = None
            for attempt in range(retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    if attempt < retries:
                        logger.warning(
                            "%s 第 %d 次失败（%s），%.1fs 后重试",
                            func.__name__, attempt + 1, e, delay,
                        )
                        time.sleep(delay)
                        delay *= backoff
            raise last_error

        return wrapper

    return decorator

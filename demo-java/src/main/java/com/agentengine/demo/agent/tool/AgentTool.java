package com.agentengine.demo.agent.tool;

import java.lang.annotation.Documented;
import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/**
 * 标注可被 Python AI 引擎回调的本地业务方法（Step 1.2 实现自动扫描与回调端点）。
 */
@Target(ElementType.METHOD)
@Retention(RetentionPolicy.RUNTIME)
@Documented
public @interface AgentTool {

    String name();

    String description();

    String riskLevel() default "low";
}

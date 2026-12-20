package com.agentengine.demo.agent.config;

import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Python AI 引擎接入配置（零业务反向依赖，二阶段完成后可直接抽离为独立 Starter）。
 */
@ConfigurationProperties(prefix = "agent.engine")
public class AgentEngineProperties {

    private String baseUrl = "http://localhost:8000";
    private String defaultTenantId = "demo_tenant";
    private int connectTimeoutMs = 5000;
    private int readTimeoutMs = 60000;
    private String toolCallbackPath = "/agent-sdk/tools/invoke";

    public String getBaseUrl() {
        return baseUrl;
    }

    public void setBaseUrl(String baseUrl) {
        this.baseUrl = baseUrl;
    }

    public String getDefaultTenantId() {
        return defaultTenantId;
    }

    public void setDefaultTenantId(String defaultTenantId) {
        this.defaultTenantId = defaultTenantId;
    }

    public int getConnectTimeoutMs() {
        return connectTimeoutMs;
    }

    public void setConnectTimeoutMs(int connectTimeoutMs) {
        this.connectTimeoutMs = connectTimeoutMs;
    }

    public int getReadTimeoutMs() {
        return readTimeoutMs;
    }

    public void setReadTimeoutMs(int readTimeoutMs) {
        this.readTimeoutMs = readTimeoutMs;
    }

    public String getToolCallbackPath() {
        return toolCallbackPath;
    }

    public void setToolCallbackPath(String toolCallbackPath) {
        this.toolCallbackPath = toolCallbackPath;
    }
}

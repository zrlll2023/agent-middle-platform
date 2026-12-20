package com.agentengine.demo.agent.client;

import com.agentengine.demo.agent.config.AgentEngineProperties;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Mono;

import java.util.Map;

/**
 * 与 agent-engine-python 通信的轻量客户端骨架（Step 1.1/1.2 逐步补充知识库与 SSE 对话接口）。
 */
public class AgentClient {

    private final WebClient webClient;
    private final AgentEngineProperties properties;

    public AgentClient(WebClient webClient, AgentEngineProperties properties) {
        this.webClient = webClient;
        this.properties = properties;
    }

    @SuppressWarnings("unchecked")
    public Mono<Map<String, Object>> health() {
        return webClient.get()
                .uri("/health")
                .header("X-Tenant-Id", properties.getDefaultTenantId())
                .retrieve()
                .bodyToMono(Map.class)
                .map(map -> (Map<String, Object>) map);
    }

    public WebClient getWebClient() {
        return webClient;
    }

    public AgentEngineProperties getProperties() {
        return properties;
    }
}

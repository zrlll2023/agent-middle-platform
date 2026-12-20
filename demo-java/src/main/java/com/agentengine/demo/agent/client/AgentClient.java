package com.agentengine.demo.agent.client;

import com.agentengine.demo.agent.config.AgentEngineProperties;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.MediaType;
import org.springframework.http.client.MultipartBodyBuilder;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.util.StringUtils;
import org.springframework.web.reactive.function.BodyInserters;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

import java.util.Map;

/**
 * 与 agent-engine-python 通信的轻量客户端（零业务反向依赖，二阶段完成后可直接抽离为独立 Starter）。
 */
public class AgentClient {

    private static final String TENANT_HEADER = "X-Tenant-Id";
    private static final ParameterizedTypeReference<Map<String, Object>> MAP_TYPE =
            new ParameterizedTypeReference<>() {};
    private static final ParameterizedTypeReference<ServerSentEvent<String>> SSE_TYPE =
            new ParameterizedTypeReference<>() {};

    private final WebClient webClient;
    private final AgentEngineProperties properties;

    /**
     * 构造 AgentClient 实例。
     */
    public AgentClient(WebClient webClient, AgentEngineProperties properties) {
        this.webClient = webClient;
        this.properties = properties;
    }

    /**
     * 解析本次请求生效的租户 ID，未显式传入时回退至默认配置。
     */
    private String resolveTenant(String tenantId) {
        return StringUtils.hasText(tenantId) ? tenantId : properties.getDefaultTenantId();
    }

    /**
     * 调用 Python 引擎存活探针接口。
     */
    public Mono<Map<String, Object>> health() {
        return webClient.get()
                .uri("/health")
                .header(TENANT_HEADER, properties.getDefaultTenantId())
                .retrieve()
                .bodyToMono(MAP_TYPE);
    }

    /**
     * 创建知识库。
     */
    public Mono<Map<String, Object>> createKnowledgeBase(String tenantId, Map<String, Object> payload) {
        return webClient.post()
                .uri("/api/v1/knowledge/bases")
                .header(TENANT_HEADER, resolveTenant(tenantId))
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(payload)
                .retrieve()
                .bodyToMono(MAP_TYPE);
    }

    /**
     * 查询当前租户的知识库列表。
     */
    public Mono<Map<String, Object>> listKnowledgeBases(String tenantId) {
        return webClient.get()
                .uri("/api/v1/knowledge/bases")
                .header(TENANT_HEADER, resolveTenant(tenantId))
                .retrieve()
                .bodyToMono(MAP_TYPE);
    }

    /**
     * 上传本地文档字节流至指定知识库并触发解析入库。
     * <p>
     * 内部使用 MultipartBodyBuilder 构造 multipart/form-data 请求体，
     * 并覆写 ByteArrayResource#getFilename 确保 Python 端能正确识别原始文件后缀。
     */
    public Mono<Map<String, Object>> uploadDocument(
            String tenantId,
            String kbId,
            String filename,
            byte[] fileBytes,
            String title
    ) {
        // 1. 组装表单普通字段（kb_id 及可选展示标题）
        MultipartBodyBuilder builder = new MultipartBodyBuilder();
        builder.part("kb_id", kbId);
        if (StringUtils.hasText(title)) {
            builder.part("title", title);
        }

        // 2. 包装文件字节流并显式保留原始文件名，供引擎判断 pdf/docx/md/txt 格式
        ByteArrayResource resource = new ByteArrayResource(fileBytes) {
            @Override
            public String getFilename() {
                return filename;
            }
        };
        builder.part("file", resource);

        // 3. 携带租户上下文发送 multipart 上传请求至 Python 引擎
        return webClient.post()
                .uri("/api/v1/knowledge/documents")
                .header(TENANT_HEADER, resolveTenant(tenantId))
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(BodyInserters.fromMultipartData(builder.build()))
                .retrieve()
                .bodyToMono(MAP_TYPE);
    }

    /**
     * 查询文档列表，可选按知识库 ID 或 code 过滤。
     */
    public Mono<Map<String, Object>> listDocuments(String tenantId, String kbId) {
        return webClient.get()
                .uri(uriBuilder -> {
                    var builder = uriBuilder.path("/api/v1/knowledge/documents");
                    if (StringUtils.hasText(kbId)) {
                        builder.queryParam("kb_id", kbId);
                    }
                    return builder.build();
                })
                .header(TENANT_HEADER, resolveTenant(tenantId))
                .retrieve()
                .bodyToMono(MAP_TYPE);
    }

    /**
     * 按 docId 查询单篇文档详情及异步解析进度（pending / parsing / ready / failed）。
     */
    public Mono<Map<String, Object>> getDocument(String tenantId, String docId) {
        return webClient.get()
                .uri("/api/v1/knowledge/documents/{docId}", docId)
                .header(TENANT_HEADER, resolveTenant(tenantId))
                .retrieve()
                .bodyToMono(MAP_TYPE);
    }

    /**
     * 调用混合检索调试接口。
     */
    public Mono<Map<String, Object>> retrieveKnowledge(String tenantId, Map<String, Object> payload) {
        return webClient.post()
                .uri("/api/v1/knowledge/retrieve")
                .header(TENANT_HEADER, resolveTenant(tenantId))
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(payload)
                .retrieve()
                .bodyToMono(MAP_TYPE);
    }

    /**
     * 同步发起知识库问答（需确保 payload 中 stream=false）。
     */
    public Mono<Map<String, Object>> runSync(String tenantId, Map<String, Object> payload) {
        return webClient.post()
                .uri("/api/v1/runs")
                .header(TENANT_HEADER, resolveTenant(tenantId))
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(payload)
                .retrieve()
                .bodyToMono(MAP_TYPE);
    }

    /**
     * 流式发起知识库问答，消费 Python 引擎推送的结构化 SSE 事件帧。
     */
    public Flux<ServerSentEvent<String>> runStream(String tenantId, Map<String, Object> payload) {
        return webClient.post()
                .uri("/api/v1/runs")
                .header(TENANT_HEADER, resolveTenant(tenantId))
                .contentType(MediaType.APPLICATION_JSON)
                .accept(MediaType.TEXT_EVENT_STREAM)
                .bodyValue(payload)
                .retrieve()
                .bodyToFlux(SSE_TYPE);
    }

    /**
     * 获取底层 WebClient 实例。
     */
    public WebClient getWebClient() {
        return webClient;
    }

    /**
     * 获取引擎客户端配置属性。
     */
    public AgentEngineProperties getProperties() {
        return properties;
    }
}

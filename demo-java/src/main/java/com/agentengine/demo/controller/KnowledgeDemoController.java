package com.agentengine.demo.controller;

import com.agentengine.demo.agent.client.AgentClient;
import org.springframework.http.MediaType;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;
import reactor.core.publisher.Flux;

import java.io.IOException;
import java.util.HashMap;
import java.util.Map;

/**
 * Step 1.1 跨语言联调演示控制器，将请求透传至 Python 引擎并保留租户上下文。
 */
@RestController
@RequestMapping("/demo/knowledge")
public class KnowledgeDemoController {

    private final AgentClient agentClient;

    /**
     * 注入 AgentClient 实例。
     */
    public KnowledgeDemoController(AgentClient agentClient) {
        this.agentClient = agentClient;
    }

    /**
     * 演示创建知识库。
     */
    @PostMapping("/bases")
    public Map<String, Object> createBase(
            @RequestHeader(value = "X-Tenant-Id", required = false) String tenantId,
            @RequestBody Map<String, Object> payload
    ) {
        return agentClient.createKnowledgeBase(tenantId, payload).block();
    }

    /**
     * 演示查询知识库列表。
     */
    @GetMapping("/bases")
    public Map<String, Object> listBases(
            @RequestHeader(value = "X-Tenant-Id", required = false) String tenantId
    ) {
        return agentClient.listKnowledgeBases(tenantId).block();
    }

    /**
     * 演示上传文档至指定知识库。
     */
    @PostMapping(value = "/documents", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public Map<String, Object> uploadDocument(
            @RequestHeader(value = "X-Tenant-Id", required = false) String tenantId,
            @RequestParam("kb_id") String kbId,
            @RequestParam("file") MultipartFile file,
            @RequestParam(value = "title", required = false) String title
    ) throws IOException {
        String filename = file.getOriginalFilename() != null ? file.getOriginalFilename() : "upload.txt";
        return agentClient.uploadDocument(tenantId, kbId, filename, file.getBytes(), title).block();
    }

    /**
     * 演示查询文档列表。
     */
    @GetMapping("/documents")
    public Map<String, Object> listDocuments(
            @RequestHeader(value = "X-Tenant-Id", required = false) String tenantId,
            @RequestParam(value = "kb_id", required = false) String kbId
    ) {
        return agentClient.listDocuments(tenantId, kbId).block();
    }

    /**
     * 演示查询单篇文档详情及后台异步解析状态。
     */
    @GetMapping("/documents/{docId}")
    public Map<String, Object> getDocument(
            @RequestHeader(value = "X-Tenant-Id", required = false) String tenantId,
            @PathVariable("docId") String docId
    ) {
        return agentClient.getDocument(tenantId, docId).block();
    }

    /**
     * 演示混合检索调试接口。
     */
    @PostMapping("/retrieve")
    public Map<String, Object> retrieve(
            @RequestHeader(value = "X-Tenant-Id", required = false) String tenantId,
            @RequestBody Map<String, Object> payload
    ) {
        return agentClient.retrieveKnowledge(tenantId, payload).block();
    }

    /**
     * 演示同步知识库溯源问答。
     */
    @PostMapping("/runs")
    public Map<String, Object> runSync(
            @RequestHeader(value = "X-Tenant-Id", required = false) String tenantId,
            @RequestBody Map<String, Object> payload
    ) {
        Map<String, Object> body = new HashMap<>(payload);
        body.put("stream", false);
        return agentClient.runSync(tenantId, body).block();
    }

    /**
     * 演示流式知识库溯源问答（SSE 透传）。
     */
    @PostMapping(value = "/runs/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<ServerSentEvent<String>> runStream(
            @RequestHeader(value = "X-Tenant-Id", required = false) String tenantId,
            @RequestBody Map<String, Object> payload
    ) {
        Map<String, Object> body = new HashMap<>(payload);
        body.put("stream", true);
        return agentClient.runStream(tenantId, body);
    }
}

package com.agentengine.demo.agent.config;

import com.agentengine.demo.agent.client.AgentClient;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.PropertyNamingStrategies;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.codec.json.Jackson2JsonDecoder;
import org.springframework.http.codec.json.Jackson2JsonEncoder;
import org.springframework.web.reactive.function.client.ExchangeStrategies;
import org.springframework.web.reactive.function.client.WebClient;

/**
 * Python AI 引擎客户端装配配置（保持与业务层解耦，二阶段完成后可直接转为 Starter 自动装配类）。
 */
@Configuration
@EnableConfigurationProperties(AgentEngineProperties.class)
public class AgentEngineConfig {

    @Bean(name = "agentEngineWebClient")
    public WebClient agentEngineWebClient(AgentEngineProperties properties) {
        ObjectMapper engineMapper = new ObjectMapper()
                .setPropertyNamingStrategy(PropertyNamingStrategies.SNAKE_CASE)
                .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false);

        ExchangeStrategies strategies = ExchangeStrategies.builder()
                .codecs(cfg -> {
                    cfg.defaultCodecs().jackson2JsonEncoder(new Jackson2JsonEncoder(engineMapper));
                    cfg.defaultCodecs().jackson2JsonDecoder(new Jackson2JsonDecoder(engineMapper));
                })
                .build();

        return WebClient.builder()
                .baseUrl(properties.getBaseUrl())
                .exchangeStrategies(strategies)
                .build();
    }

    @Bean
    public AgentClient agentClient(WebClient agentEngineWebClient, AgentEngineProperties properties) {
        return new AgentClient(agentEngineWebClient, properties);
    }
}

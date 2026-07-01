"use client";

import React, { useEffect, useState } from "react";
import { Loader2, CheckCircle2, AlertCircle, Shield, GitBranch, Search, Edit3, Scale, FileCheck, Send, Activity, ShieldAlert } from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";

interface ResearchProgressProps {
  query: string;
  onComplete: (data: any) => void;
  onError: (error: string) => void;
}

interface EventData {
  type: string;
  data: any;
}

const PIPELINE_STEPS = [
  { id: "check_guardrails", label: "Input Guardrails", icon: Shield, waitText: "Waiting...", activeText: "Scanning input for safety..." },
  { id: "plan_research", label: "Planning", icon: GitBranch, waitText: "Waiting...", activeText: "Breaking down query into sub-tasks..." },
  { id: "retrieve_evidence", label: "Retrieval", icon: Search, waitText: "Waiting...", activeText: "Searching KB and Web..." },
  { id: "generate_report", label: "Writing", icon: Edit3, waitText: "Waiting...", activeText: "Drafting structured report..." },
  { id: "evaluate_report", label: "Evaluation", icon: Scale, waitText: "Waiting...", activeText: "Grading report quality..." },
  { id: "check_output_guardrails", label: "Output Guardrails", icon: ShieldAlert, waitText: "Waiting...", activeText: "Scanning output for safety..." },
  { id: "deliver_report", label: "Delivery", icon: Send, waitText: "Waiting...", activeText: "Preparing final delivery..." },
];

export default function ResearchProgress({ query, onComplete, onError }: ResearchProgressProps) {
  const [statusMessage, setStatusMessage] = useState<string>("Initializing research agents...");
  const [qualityScores, setQualityScores] = useState<any>(null);
  
  // Track which step we are on (index in PIPELINE_STEPS)
  const [activeStepIndex, setActiveStepIndex] = useState<number>(0);

  useEffect(() => {
    // Map status messages to steps
    const msg = statusMessage.toLowerCase();
    let idx = activeStepIndex;
    if (msg.includes("guardrail: analyzing")) idx = 0;
    else if (msg.includes("planner:")) idx = 1;
    else if (msg.includes("retriever:")) idx = 2;
    else if (msg.includes("writer:")) idx = 3;
    else if (msg.includes("evaluator:")) idx = 4;
    else if (msg.includes("guardrail: scanning")) idx = 5;
    else if (msg.includes("pipeline:")) idx = 6;
    
    if (idx > activeStepIndex) {
      setActiveStepIndex(idx);
    }
  }, [statusMessage, activeStepIndex]);

  useEffect(() => {
    const startStreaming = async () => {
      try {
        const response = await fetch("http://localhost:8080/api/research/stream", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            query: query,
            mode: "deep",
            use_internal_kb: true,
            domains: [],
          }),
        });

        if (!response.ok) {
          throw new Error(`Server returned ${response.status}`);
        }

        const reader = response.body?.getReader();
        const decoder = new TextDecoder("utf-8");

        if (!reader) throw new Error("No reader available");

        let buffer = "";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n\n");
          buffer = lines.pop() || ""; // Keep the last incomplete chunk

          for (const line of lines) {
            if (line.startsWith("data: ")) {
              const dataStr = line.slice(6);
              try {
                const event: EventData = JSON.parse(dataStr);
                
                if (event.event === "status" || event.type === "status") {
                  setStatusMessage(event.data.message || event.data);
                } else if (event.event === "quality_scores" || event.type === "quality_scores") {
                  setQualityScores(event.data);
                } else if (event.event === "final_result" || event.type === "final_result") {
                  onComplete(event.data);
                  return;
                } else if (event.event === "error" || event.type === "error") {
                  onError(event.data.message || "An error occurred");
                  return;
                }
              } catch (e) {
                console.error("Failed to parse SSE JSON", e, dataStr);
              }
            }
          }
        }
      } catch (err: any) {
        onError(err.message);
      }
    };

    startStreaming();
  }, [query, onComplete, onError]);

  return (
    <div className="w-full max-w-4xl mx-auto flex flex-col md:flex-row gap-6 mt-8">
      {/* Pipeline Tracker */}
      <div className="flex-1 glass-panel rounded-2xl p-6 text-slate-200 h-fit">
        <div className="flex items-center space-x-3 mb-6 border-b border-slate-700 pb-4">
          <Activity className="w-6 h-6 text-sky-400" />
          <h3 className="text-xl font-semibold text-slate-100">
            Pipeline Status
          </h3>
        </div>
        
        <div className="space-y-6">
          {PIPELINE_STEPS.map((step, index) => {
            const isCompleted = index < activeStepIndex;
            const isActive = index === activeStepIndex;
            const isPending = index > activeStepIndex;
            const Icon = step.icon;

            return (
              <div key={step.id} className={`flex items-start gap-4 ${isPending ? 'opacity-40' : 'opacity-100'} transition-all duration-500`}>
                <div className="relative mt-1">
                  {/* Vertical Line Connector */}
                  {index < PIPELINE_STEPS.length - 1 && (
                    <div className={`absolute top-8 left-1/2 -ml-[1px] w-[2px] h-10 ${isCompleted ? 'bg-sky-500' : 'bg-slate-700'}`} />
                  )}
                  
                  {/* Icon Circle */}
                  <div className={`w-8 h-8 rounded-full flex items-center justify-center border-2 z-10 relative bg-slate-900 
                    ${isCompleted ? 'border-sky-500 text-sky-500 bg-sky-900/20' : 
                      isActive ? 'border-indigo-400 text-indigo-400 shadow-[0_0_15px_rgba(129,140,248,0.5)]' : 
                      'border-slate-600 text-slate-500'}`}
                  >
                    {isCompleted ? <CheckCircle2 className="w-5 h-5" /> : <Icon className="w-4 h-4" />}
                  </div>
                </div>

                <div className="flex-1">
                  <h4 className={`text-sm font-bold ${isActive ? 'text-indigo-300' : isCompleted ? 'text-slate-200' : 'text-slate-500'}`}>
                    {step.label}
                  </h4>
                  <p className="text-sm text-slate-400 mt-1">
                    {isActive ? (
                      <span className="flex items-center gap-2">
                        <Loader2 className="w-3 h-3 animate-spin text-indigo-400" />
                        {step.activeText}
                      </span>
                    ) : isCompleted ? (
                      <span className="text-sky-400 text-xs font-mono">0.0s (mock)</span>
                    ) : (
                      step.waitText
                    )}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Detail / Dashboard View */}
      <div className="flex-1 flex flex-col gap-6">
        {/* Live Logs Component */}
        <div className="glass-panel rounded-2xl p-6 text-slate-200 h-fit shadow-lg">
          <h4 className="text-sm font-semibold text-slate-400 uppercase tracking-wider mb-4">Live Activity</h4>
          <AnimatePresence mode="wait">
            <motion.div
              key={statusMessage}
              initial={{ opacity: 0, x: 20 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -20 }}
              transition={{ duration: 0.3 }}
              className="p-4 bg-slate-900/80 rounded-xl border border-slate-700/50 text-sky-200 font-mono text-sm leading-relaxed"
            >
              &gt; {statusMessage}
            </motion.div>
          </AnimatePresence>
        </div>

        {/* Quality Score Dashboard */}
        {qualityScores && (
          <motion.div 
            initial={{ opacity: 0, scale: 0.95, y: 20 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            className="glass-panel rounded-2xl p-6 text-slate-200 flex-1 border border-emerald-500/30 shadow-[0_0_30px_rgba(16,185,129,0.15)]"
          >
            <div className="flex justify-between items-center mb-6">
              <h4 className="text-sm font-semibold text-emerald-400 uppercase tracking-wider flex items-center gap-2">
                <FileCheck className="w-4 h-4" />
                Quality Assurance
              </h4>
              <span className={`px-3 py-1 rounded-full text-xs font-bold ${qualityScores.overall === 'PASS' ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/50' : 'bg-red-500/20 text-red-400 border border-red-500/50'}`}>
                {qualityScores.overall}
              </span>
            </div>

            <div className="space-y-6">
              {/* Faithfulness Bar */}
              <div>
                <div className="flex justify-between text-xs mb-1 font-medium">
                  <span className="text-slate-300">Faithfulness (RAGAS)</span>
                  <span className="font-mono text-sky-400">{(qualityScores.faithfulness * 100).toFixed(0)}%</span>
                </div>
                <div className="h-2.5 bg-slate-800 rounded-full overflow-hidden shadow-inner">
                  <motion.div 
                    initial={{ width: 0 }}
                    animate={{ width: `${qualityScores.faithfulness * 100}%` }}
                    transition={{ duration: 1, ease: "easeOut" }}
                    className={`h-full ${qualityScores.faithfulness >= 0.7 ? 'bg-gradient-to-r from-emerald-600 to-emerald-400' : qualityScores.faithfulness >= 0.5 ? 'bg-gradient-to-r from-amber-600 to-amber-400' : 'bg-gradient-to-r from-red-600 to-red-400'}`}
                  />
                </div>
              </div>

              {/* Relevancy Bar */}
              <div>
                <div className="flex justify-between text-xs mb-1 font-medium">
                  <span className="text-slate-300">Answer Relevancy (RAGAS)</span>
                  <span className="font-mono text-sky-400">{(qualityScores.answer_relevancy * 100).toFixed(0)}%</span>
                </div>
                <div className="h-2.5 bg-slate-800 rounded-full overflow-hidden shadow-inner">
                  <motion.div 
                    initial={{ width: 0 }}
                    animate={{ width: `${qualityScores.answer_relevancy * 100}%` }}
                    transition={{ duration: 1, ease: "easeOut", delay: 0.2 }}
                    className={`h-full ${qualityScores.answer_relevancy >= 0.7 ? 'bg-gradient-to-r from-emerald-600 to-emerald-400' : qualityScores.answer_relevancy >= 0.5 ? 'bg-gradient-to-r from-amber-600 to-amber-400' : 'bg-gradient-to-r from-red-600 to-red-400'}`}
                  />
                </div>
              </div>

              {/* LLM Judge Gauge */}
              <div className="pt-5 border-t border-slate-700/50 mt-5 flex items-center gap-5">
                <div className="relative w-16 h-16 flex items-center justify-center shrink-0">
                  <svg className="w-full h-full transform -rotate-90 drop-shadow-lg">
                    <circle cx="32" cy="32" r="28" fill="none" stroke="currentColor" strokeWidth="6" className="text-slate-800" />
                    <motion.circle 
                      cx="32" cy="32" r="28" fill="none" stroke="currentColor" strokeWidth="6" 
                      className={qualityScores.llm_judge_score >= 8 ? 'text-emerald-500' : qualityScores.llm_judge_score >= 6 ? 'text-amber-500' : 'text-red-500'}
                      strokeDasharray="175.93"
                      initial={{ strokeDashoffset: 175.93 }}
                      animate={{ strokeDashoffset: 175.93 - (175.93 * (qualityScores.llm_judge_score / 10)) }}
                      transition={{ duration: 1.5, ease: "easeOut", delay: 0.4 }}
                      strokeLinecap="round"
                    />
                  </svg>
                  <div className="absolute flex flex-col items-center justify-center">
                    <span className="text-lg font-extrabold text-slate-100">{qualityScores.llm_judge_score}</span>
                  </div>
                </div>
                <div className="flex-1">
                  <h5 className="text-sm font-semibold text-slate-200">LLM Judge Assessment</h5>
                  <p className="text-xs text-slate-400 mt-1 line-clamp-3 italic">"{qualityScores.llm_judge_feedback || "Report graded successfully."}"</p>
                </div>
              </div>

            </div>
          </motion.div>
        )}
      </div>
    </div>
  );
}

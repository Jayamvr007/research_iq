"use client";

import React, { useState } from "react";
import { Search, Brain, Zap, ShieldAlert } from "lucide-react";
import ResearchProgress from "@/components/ResearchProgress";
import ChatMessage from "@/components/ChatMessage";

export default function Home() {
  const [query, setQuery] = useState("");
  const [isResearching, setIsResearching] = useState(false);
  const [activeQuery, setActiveQuery] = useState("");
  
  // Results state
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    
    setResult(null);
    setError(null);
    setActiveQuery(query);
    setIsResearching(true);
  };

  const handleComplete = (data: any) => {
    setResult(data);
    setIsResearching(false);
  };

  const handleError = (errMsg: string) => {
    setError(errMsg);
    setIsResearching(false);
  };

  return (
    <main className="min-h-screen flex flex-col items-center py-20 px-4 md:px-8">
      
      {/* Hero Header */}
      {!isResearching && !result && (
        <div className="flex flex-col items-center justify-center text-center max-w-3xl mb-12 mt-10">
          <div className="flex items-center space-x-3 mb-6">
            <Brain className="w-12 h-12 text-sky-400" />
            <h1 className="text-5xl font-extrabold tracking-tight bg-gradient-to-br from-white to-slate-400 bg-clip-text text-transparent">
              ResearchIQ
            </h1>
          </div>
          <p className="text-lg text-slate-400 mb-8 max-w-2xl">
            The enterprise-grade autonomous research agent. Powered by LangGraph, CrewAI, and Hybrid Search.
          </p>
        </div>
      )}

      {/* Search Bar */}
      <form 
        onSubmit={handleSearch}
        className={`w-full transition-all duration-500 ease-in-out ${isResearching || result ? "max-w-4xl" : "max-w-2xl"}`}
      >
        <div className="relative group">
          <div className="absolute inset-y-0 left-0 pl-4 flex items-center pointer-events-none">
            <Search className="h-5 w-5 text-sky-400 group-focus-within:text-sky-300 transition-colors" />
          </div>
          <input
            type="text"
            className="block w-full pl-12 pr-32 py-4 bg-slate-800/40 border border-slate-700/50 rounded-full text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-sky-500/50 focus:border-sky-500/50 backdrop-blur-md shadow-lg transition-all"
            placeholder="Ask a complex research question... (e.g., 'Compare Llama 3 and Mistral 8x22B')"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            disabled={isResearching}
          />
          <div className="absolute inset-y-0 right-2 flex items-center">
            <button
              type="submit"
              disabled={!query.trim() || isResearching}
              className="px-6 py-2 bg-gradient-to-r from-sky-500 to-indigo-500 hover:from-sky-400 hover:to-indigo-400 text-white font-medium rounded-full disabled:opacity-50 transition-all shadow-md flex items-center space-x-2"
            >
              <span>Research</span>
              <Zap className="w-4 h-4" />
            </button>
          </div>
        </div>
      </form>

      {/* Error Message */}
      {error && (
        <div className="mt-8 max-w-2xl w-full p-4 bg-red-900/30 border border-red-500/50 rounded-xl flex items-start space-x-3 text-red-200">
          <ShieldAlert className="w-6 h-6 text-red-400 flex-shrink-0" />
          <div>
            <h4 className="font-semibold text-red-300">Guardrail / Execution Error</h4>
            <p className="text-sm mt-1">{error}</p>
          </div>
        </div>
      )}

      {/* SSE Progress Component */}
      {isResearching && (
        <div className="w-full mt-8 flex flex-col items-center">
          <ResearchProgress 
            query={activeQuery}
            onComplete={handleComplete}
            onError={handleError}
          />
        </div>
      )}

      {/* Final Report */}
      {result && !isResearching && (
        <ChatMessage 
          report={result.report}
          citations={result.citations}
        />
      )}

    </main>
  );
}

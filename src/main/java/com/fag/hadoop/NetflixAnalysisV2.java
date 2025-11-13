package com.fag.hadoop;

import com.opencsv.CSVParser;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

import java.io.IOException;
import java.util.*;
import java.util.stream.Collectors;

public class NetflixAnalysisV2 {

    // =========================================================================
    // CLASSE MAPPER
    // =========================================================================
    public static class NetflixMapper extends Mapper<LongWritable, Text, Text, Text> {

        private final Text wordKey = new Text();
        private final Text outValue = new Text();
        private static final Text STATS_KEY = new Text("STATS");
        private final CSVParser csvParser = new CSVParser();

        private static final Set<String> stopwords = new HashSet<>(Arrays.asList(
                "a", "an", "and", "the", "in", "on", "of", "to", "for", "with", "is", "are", "was", "were",
                "he", "she", "it", "they", "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
                "your", "yours", "yourself", "yourselves", "him", "his", "himself", "her", "hers", "herself",
                "its", "itself", "them", "their", "theirs", "themselves", "what", "which", "who", "whom",
                "this", "that", "these", "those", "am", "be", "been", "being", "have", "has", "had", "having",
                "do", "does", "did", "doing", "but", "if", "or", "because", "as", "until", "while", "at",
                "by", "about", "against", "between", "into", "through", "during", "before", "after", "above",
                "below", "from", "up", "down", "out", "off", "over", "under", "again", "further", "then",
                "once", "here", "there", "when", "where", "why", "how", "all", "any", "both", "each", "few",
                "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
                "than", "too", "very", "s", "t", "can", "will", "just", "don", "don't", "should", "should've",
                "now", "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren", "aren't", "couldn", "couldn't",
                "didn", "didn't", "doesn", "doesn't", "hadn", "hadn't", "hasn", "hasn't", "haven", "haven't",
                "isn", "isn't", "ma", "mightn", "mightn't", "mustn", "mustn't", "needn", "needn't", "shan",
                "shan't", "shouldn", "shouldn't", "wasn", "wasn't", "weren", "weren't", "won", "won't",
                "wouldn", "wouldn't"
        ));

        private String normalizeDuration(String type, String duration) {
            if (duration == null || duration.isEmpty()) return "Unknown";
            try {
                String num = duration.split(" ")[0];
                if (type.equalsIgnoreCase("Movie")) {
                    return num + " min";
                } else if (type.equalsIgnoreCase("TV Show")) {
                    // Junta "1 Season" e "1 Seasons"
                    return num + " Season(s)";
                }
            } catch (Exception e) {
                return "Unknown";
            }
            return duration;
        }

        @Override
        protected void map(LongWritable key, Text value, Context context) throws IOException, InterruptedException {
            if (key.get() == 0 && value.toString().contains("show_id,type,title")) {
                return;
            }

            String[] columns = csvParser.parseLine(value.toString());
            if (columns == null || columns.length < 12) {
                return;
            }

            String type = columns[1].trim();
            String title = columns[2].trim();
            String duration = columns[9].trim();
            String genres = columns[10].trim();
            String description = columns[11].trim();

            if (!type.isEmpty()) {
                wordKey.set("TYPE_" + type);
                outValue.set("1");
                context.write(wordKey, outValue);
            }

            String normalizedDuration = normalizeDuration(type, duration);
            wordKey.set("DUR_" + normalizedDuration);
            outValue.set("1");
            context.write(wordKey, outValue);

            if (!genres.isEmpty()) {
                String[] genreList = genres.split(",\\s*");
                for (String genre : genreList) {
                    wordKey.set("GENRE_" + genre.trim());
                    outValue.set("1");
                    context.write(wordKey, outValue);
                }
            }

            String normalizedDesc = description
                    .toLowerCase()
                    .replaceAll("'s\\b", "")
                    .replaceAll("[^a-zA-Z'\\s]", " ")
                    .replaceAll("\\s+", " ").trim();

            if (normalizedDesc.isEmpty()) {
                return;
            }

            String[] words = normalizedDesc.split("\\s+");
            int wordCount = words.length;

            // o reducer vai calcular a média usando os dados do stats_key.

            outValue.set(wordCount + ":" + title);
            context.write(STATS_KEY, outValue);

            for (String word : words) {
                if (!word.isEmpty() && !stopwords.contains(word)) {
                    wordKey.set(word);
                    outValue.set("1");
                    context.write(wordKey, outValue);
                }
            }
        }
    }

    // =========================================================================
    // CLASSE REDUCER
    // =========================================================================
    public static class NetflixReducer extends Reducer<Text, Text, Text, Text> {
        private String titleWithLongestDesc = "";
        private int maxWords = 0;
        private String titleWithShortestDesc = "";
        private int minWords = Integer.MAX_VALUE;
        private long totalWordsInAllDescriptions = 0;

        // contador para o total de descrições
        private long totalDescriptionsProcessed = 0;

        private final Map<String, Integer> wordFrequencies = new HashMap<>();
        private final Map<String, Integer> genreCounts = new HashMap<>();
        private final Map<String, Integer> typeCounts = new HashMap<>();
        private final Map<String, Integer> durationCounts = new HashMap<>();

        @Override
        protected void reduce(Text key, Iterable<Text> values, Context context) throws IOException, InterruptedException {

            String keyString = key.toString();

            if (keyString.equals("STATS")) {
                for (Text val : values) {
                    // incrementa o contador para cada descrição
                    this.totalDescriptionsProcessed++;

                    String[] parts = val.toString().split(":", 2);
                    if (parts.length < 2) continue;

                    int wordCount = Integer.parseInt(parts[0]);
                    String title = parts[1];

                    if (wordCount > maxWords) {
                        maxWords = wordCount;
                        titleWithLongestDesc = title;
                    }
                    if (wordCount < minWords) {
                        minWords = wordCount;
                        titleWithShortestDesc = title;
                    }
                    totalWordsInAllDescriptions += wordCount;
                }
            }

            else if (keyString.startsWith("GENRE_")) {
                int sum = 0;
                for (Text val : values) { sum += Integer.parseInt(val.toString()); }
                genreCounts.put(keyString.substring(6), sum);
            }
            else if (keyString.startsWith("TYPE_")) {
                int sum = 0;
                for (Text val : values) { sum += Integer.parseInt(val.toString()); }
                typeCounts.put(keyString.substring(5), sum);
            }
            else if (keyString.startsWith("DUR_")) {
                int sum = 0;
                for (Text val : values) { sum += Integer.parseInt(val.toString()); }
                durationCounts.put(keyString.substring(4), sum);
            }
            else {
                int sum = 0;
                for (Text val : values) { sum += Integer.parseInt(val.toString()); }
                wordFrequencies.put(keyString, sum);
            }
        }

        // função auxiliar para ordenar e escrever top N
        private List<Map.Entry<String, Integer>> writeTopN(Map<String, Integer> map, String title, Context context, int n) throws IOException, InterruptedException {
            List<Map.Entry<String, Integer>> sortedList = map.entrySet()
                    .stream()
                    .sorted(Map.Entry.<String, Integer>comparingByValue().reversed())
                    .collect(Collectors.toList());

            context.write(new Text(title), new Text());
            int limit = Math.min(n, sortedList.size());
            for (int i = 0; i < limit; i++) {
                Map.Entry<String, Integer> entry = sortedList.get(i);
                context.write(new Text("\t" + (i + 1) + ". " + entry.getKey()), new Text(entry.getValue() + " ocorrências"));
            }
            return sortedList;
        }

        @Override
        protected void cleanup(Context context) throws IOException, InterruptedException {

            context.write(new Text(""), new Text(""));
            context.write(new Text("--- Análise Completa do Catálogo Netflix ---"), new Text());
            context.write(new Text("============================================="), new Text());

            context.write(new Text("\n1. Contagem de Tipo (Filme vs. Série):"), new Text());
            long totalTitles = 0;
            for (Map.Entry<String, Integer> entry : typeCounts.entrySet()) {
                totalTitles += entry.getValue();
                context.write(new Text("\t- " + entry.getKey()), new Text(entry.getValue() + " títulos"));
            }

            context.write(new Text(""), new Text(""));

            List<Map.Entry<String, Integer>> sortedGenres = writeTopN(genreCounts, "\n2. Top 5 Gêneros Mais Populares:", context, 5);
            if (totalTitles > 0) {
                context.write(new Text(""), new Text(""));
                context.write(new Text("\nPercentual dos Top Gêneros no catálogo:"), new Text());
                for (int i = 0; i < Math.min(5, sortedGenres.size()); i++) {
                    Map.Entry<String, Integer> entry = sortedGenres.get(i);
                    double perc = 100.0 * entry.getValue() / totalTitles;
                    context.write(new Text(String.format("\t- %s: %.2f%%", entry.getKey(), perc)), new Text(" (" + entry.getValue() + " títulos)"));
                }
            }

            context.write(new Text(""), new Text(""));

            writeTopN(durationCounts, "\n3. Top 5 Durações Mais Comuns:", context, 5);

            context.write(new Text(""), new Text(""));
            context.write(new Text("\n--- Análise de Descrições da Netflix ---"), new Text());
            context.write(new Text("=========================================="), new Text());

            context.write(new Text("\n4. Título com a Descrição MAIS LONGA:"), new Text());
            context.write(new Text("\t- Título: " + titleWithLongestDesc), new Text(" (" + maxWords + " palavras)"));

            context.write(new Text("\n5. Título com a Descrição MAIS CURTA:"), new Text());
            context.write(new Text("\t- Título: " + titleWithShortestDesc), new Text(" (" + minWords + " palavras)"));

            context.write(new Text("\n6. Número TOTAL de palavras em todas as descrições:"), new Text());
            context.write(new Text("\t- Total: " + totalWordsInAllDescriptions), new Text(" palavras"));

            context.write(new Text("\n7. Média de palavras por descrição:"), new Text());
            if (this.totalDescriptionsProcessed > 0) {
                double averageWords = (double) this.totalWordsInAllDescriptions / this.totalDescriptionsProcessed;
                context.write(new Text("\t- Média:"), new Text(String.format("%.2f palavras", averageWords)));
            } else {
                context.write(new Text("\t- Média:"), new Text("N/A"));
            }

            List<Map.Entry<String, Integer>> sortedWordsDesc = wordFrequencies.entrySet()
                    .stream()
                    .sorted(Map.Entry.<String, Integer>comparingByValue().reversed())
                    .collect(Collectors.toList());

            context.write(new Text(""), new Text(""));
            context.write(new Text("\n8. Top 5 palavras MAIS repetidas (excluindo stopwords):"), new Text());
            int topN = Math.min(5, sortedWordsDesc.size());
            for (int i = 0; i < topN; i++) {
                Map.Entry<String, Integer> entry = sortedWordsDesc.get(i);
                context.write(new Text("\t" + (i + 1) + ". " + entry.getKey()), new Text(entry.getValue() + " vezes"));
            }

            context.write(new Text(""), new Text(""));
            context.write(new Text("\n9. Top 5 palavras MENOS repetidas (excluindo stopwords):"), new Text());
            int bottomN = Math.min(5, sortedWordsDesc.size());
            for (int i = 0; i < bottomN; i++) {
                Map.Entry<String, Integer> entry = sortedWordsDesc.get(sortedWordsDesc.size() - 1 - i);
                context.write(new Text("\t" + (i + 1) + ". " + entry.getKey()), new Text(entry.getValue() + " vez(es)"));
            }
        }
    }

    // =========================================================================
    // MÉTODO MAIN (DRIVER)
    // =========================================================================
    public static void main(String[] args) throws Exception {
        if (args.length != 2) {
            System.err.println("Uso: NetflixAnalysisV2 <caminho_de_entrada> <caminho_de_saida>");
            System.exit(-1);
        }

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "Análise Completa Netflix");

        job.setJarByClass(NetflixAnalysisV2.class);
        job.setMapperClass(NetflixMapper.class);
        job.setReducerClass(NetflixReducer.class);

        job.setNumReduceTasks(1);
        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(Text.class);
        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        System.exit(job.waitForCompletion(true) ? 0 : 1);
    }
}
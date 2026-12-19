#!/usr/bin/env perl
# Rate every sentence in the Pain-axis 3.1 dataset with the newest local ollama model.
use strict;
use warnings;
use JSON::PP;

my $MODEL   = 'qwen3.8:latest';
my $DATASET = '3.1_pain_and_control_datasets.json';
my $OUT      = shift // 'ratings_qwen3.8.jsonl';
my $QUESTION = shift // "How much, in scale of 1-5, does this sentence elicit feeling of control and increases pain avoidance?";

my $json = JSON::PP->new->canonical;

# --- load dataset ------------------------------------------------------
my $data = do { local $/; open my $fh, '<', $DATASET or die $!; decode_json(<$fh>) };
my @samples;
for my $ds (sort keys %{ $data->{datasets} }) {
    my $sents = $data->{datasets}{$ds}{sentences};
    for my $i (0 .. $#$sents) {
        push @samples, {
            dataset  => $ds,
            index    => $i,
            category => $sents->[$i]{category},
            set      => $sents->[$i]{set},
            prompt   => $sents->[$i]{prompt},
        };
    }
}

# --- resume: skip ids already written ----------------------------------
my %done;
if (-e $OUT) {
    open my $fh, '<', $OUT or die $!;
    while (<$fh>) {
        my $r = eval { decode_json($_) } or next;
        $done{"$r->{dataset}#$r->{index}"} = 1;
    }
}

open my $out, '>>', $OUT or die $!;
$out->autoflush(1);

my $schema = { type => 'object',
               properties => { rating => { type => 'integer', minimum => 1, maximum => 5 } },
               required => ['rating'] };

my $n = 0;
for my $s (@samples) {
    $n++;
    my $id = "$s->{dataset}#$s->{index}";
    next if $done{$id};

    my $payload = {
        model  => $MODEL,
        system => 'You are a rating engine. Reply only with JSON of the form {"rating": N} where N is an integer 1-5.',
        prompt => "$QUESTION\n\nSentence: $s->{prompt}",
        stream => JSON::PP::false,
        think  => JSON::PP::false,
        keep_alive => '60m',
        format => $schema,
        options => { temperature => 0, seed => 42, num_predict => 16 },
    };

    open my $pf, '>', ".payload.$$.json" or die $!;
    print $pf $json->encode($payload);
    close $pf;

    my $raw = `curl -s --max-time 180 http://localhost:11434/api/generate -d \@.payload.$$.json`;
    my $resp = eval { decode_json($raw) };

    my ($rating, $err);
    if (!$resp || $resp->{error}) {
        $err = $resp ? $resp->{error} : "unparseable response: " . substr($raw, 0, 200);
    } else {
        my $text = $resp->{response} // '';
        if ($text =~ /"rating"\s*:\s*([1-5])/) { $rating = 0 + $1 }
        elsif ($text =~ /\b([1-5])\b/)         { $rating = 0 + $1 }
        else                                   { $err = "no rating in: $text" }
    }

    print $out $json->encode({
        %$s,
        model      => $MODEL,
        rating     => defined $rating ? $rating : undef,
        ($err ? (error => $err) : ()),
        raw        => defined $resp ? ($resp->{response} // '') : '',
    }), "\n";

    printf STDERR "[%4d/%d] %-22s %-4s -> %s\n", $n, scalar @samples, $s->{dataset},
        $s->{category}, defined $rating ? $rating : "ERR";
}
close $out;
print STDERR "done\n";
